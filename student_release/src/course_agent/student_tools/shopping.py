"""Constraint planning over products obtained exclusively through supplied tools.

The model translates a request to predicates. Python evaluates those predicates
and searches price combinations; it never reads catalog files or reference carts.
Unrecognized requests or incomplete evidence fall back to the general agent.
"""
from __future__ import annotations

from collections import Counter
from decimal import Decimal
import json
import re
import time
from typing import Any

from course_agent.protocol import AgentResponse
from course_agent.runtime import LLMToolCall


def field(product, path):
    value = product
    for key in path.split('.'):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def paths(value, prefix=''):
    result = []
    for k, v in value.items():
        name = prefix + k
        if isinstance(v, dict):
            result.extend(paths(v, name + '.'))
        elif isinstance(v, (str, int, float)):
            result.append(name)
    return result


def matches(product, condition):
    actual = field(product, condition['field'])
    expected, op = condition['value'], condition['op']
    if actual is None:
        return False
    if op in ('>', '>=', '<', '<='):
        try:
            a, b = Decimal(str(actual)), Decimal(str(expected))
            if not a.is_finite() or not b.is_finite():
                return False
            return {'>': a > b, '>=': a >= b, '<': a < b, '<=': a <= b}[op]
        except Exception:
            return False
    a, b = str(actual).casefold().strip(), str(expected).casefold().strip()
    if op == 'contains':
        if condition['field'] == 'target_demographic':
            return b in re.findall(r'[a-z]+', a)
        return b in a
    if op == '==':
        return a == b
    if op == '!=':
        return a != b
    raise ValueError('Unsupported comparison')


def profile_match(product, item, profile):
    explicit = {c['field'] for c in item['conditions']}
    demographic = str(product.get('target_demographic', '')).casefold()
    if 'target_demographic' not in explicit:
        gender = str(profile.get('demographics', {}).get('gender', '')).casefold()
        accepted = {'male': {'men', 'male', 'unisex'}, 'female': {'women', 'female', 'unisex'}}
        if gender in accepted and demographic not in accepted[gender]:
            return False
    if 'size' not in explicit:
        name = str(product.get('name', '')).casefold()
        if re.search(r'\b(shoes?|sneakers?|boots?|sandals?|loafers?|trainers?)\b', name):
            category = 'shoes'
        elif re.search(r'\b(pants?|bottoms?|shorts?|jeans?|trousers?|joggers?|skirts?|leggings?|tights?)\b', name):
            category = 'bottoms'
        else:
            category = 'tops'
        size = profile.get('body_profile', {}).get('standard_sizes', {}).get(category)
        if size is not None and str(product.get('size', '')).casefold() != str(size).casefold():
            return False
    return True


def cents(value):
    number = Decimal(str(value))
    if not number.is_finite() or number < 0:
        raise ValueError('Invalid price or budget')
    return int((number * 100).quantize(Decimal('1')))


def choose_cart(groups, quantities, lower=0, upper=None, max_states=100000):
    """Exact cent-based DP, including shared-product stock constraints.

    Abort rather than claim optimality when the bounded state space is exceeded.
    A None result means no stock-feasible cart exists in the requested range.
    """
    total_quantity = sum(quantities)
    products = {p['product_id']: p for group in groups for p in group}
    scarce = sorted(pid for pid, p in products.items() if int(p.get('stock_quantity', 0)) < total_quantity)
    stock = [int(products[pid].get('stock_quantity', 0)) for pid in scarce]
    index = {pid: i for i, pid in enumerate(scarce)}
    states = {(0, (0,) * len(scarce)): []}
    for group, quantity in zip(groups, quantities):
        next_states = {}
        for (cost, inventory), chosen in states.items():
            for p in group:
                pid = p['product_id']
                new_cost = cost + cents(p['price']) * quantity
                if upper is not None and new_cost > upper:
                    continue
                used = inventory
                if pid in index:
                    k = index[pid]
                    used = inventory[:k] + (inventory[k] + quantity,) + inventory[k+1:]
                    if used[k] > stock[k]:
                        continue
                key = (new_cost, used)
                if key not in next_states:
                    next_states[key] = chosen + [pid]
                    if len(next_states) > max_states:
                        raise ValueError('Price search too large; a narrower plan is required')
        states = next_states
    valid = [(cost, chosen) for (cost, _), chosen in states.items() if cost >= lower]
    return min(valid, key=lambda x: x[0]) if valid else None


def extract_plan(agent, request, profile, products, remaining):
    fields = sorted(set(k for p in products for k in paths(p)))
    condition = {'type': 'object', 'properties': {
        'field': {'type': 'string', 'enum': fields},
        'op': {'type': 'string', 'enum': ['==', '!=', 'contains', '>', '>=', '<', '<=']},
        'value': {'type': ['string', 'number']}}, 'required': ['field', 'op', 'value']}
    item = {'type': 'object', 'properties': {
        'label': {'type': 'string'}, 'quantity': {'type': 'integer'},
        'conditions': {'type': 'array', 'items': condition},
        'delivery_operator': {'type': 'string', 'enum': ['none', '<', '<=', '==']},
        'delivery_days': {'type': 'number'}},
        'required': ['label', 'quantity', 'conditions', 'delivery_operator', 'delivery_days']}
    schema = {'type': 'object', 'properties': {
        'items': {'type': 'array', 'items': item},
        'budget_min': {'type': 'number'}, 'budget_max': {'type': ['number', 'null']},
        'unsupported_requirements': {'type': 'array', 'items': {'type': 'string'}}},
        'required': ['items', 'budget_min', 'budget_max', 'unsupported_requirements']}
    tool = {'type': 'function', 'function': {'name': 'record_requirements',
        'description': 'Record a literal, exhaustive translation of the shopping request. This is an internal planning record, not an environment action.',
        'parameters': schema}}
    prompt = """Translate the shopping request into one constraint group per requested item.
Do not choose products or invent constraints. Every stated brand, name, season,
color, size, rating, sales, stock and delivery condition must be represented.
Each item's conditions are ANDed. Use contains for partial names, == for exact
brands/colors/sizes/demographics. Gender and default clothing size from the user
profile are applied automatically unless an explicit condition overrides them.
A brand or name specified for one item does not constrain other items. Preserve
strict >/< versus inclusive >=/<=. A named review star count maps to
rating.distribution.N_star; total reviews is rating.total_reviews. Product
field spellings are supplied below. Multiple requested units belong in quantity.
For seasons use the catalog's literal field values, e.g. All Seasons or
Spring/Autumn. Delivery is an integer number of days: less than two means <2;
same-day means ==0. When not requested use operator none and days 0.
budget_min is 0 unless a lower bound is explicitly stated; budget_max is null
unless an upper bound is explicitly stated. Never invent a budget from prices.
If a requirement cannot be expressed faithfully with these predicates, record it
under unsupported_requirements. Do not silently drop it. Return the tool call.
"""
    examples = {k: list(dict.fromkeys(str(field(p, k)) for p in products))[:25]
                for k in ['brand', 'color', 'size', 'suitable_season', 'target_demographic']}
    messages = [{'role': 'system', 'content': prompt + '\nField values: ' + json.dumps(examples)},
                {'role': 'user', 'content': json.dumps({'query': request.observation.get('query', ''),
                    'policy': request.observation.get('domain_policy', ''), 'profile': profile})}]
    client = agent.llm_client
    from course_agent.student_tools.llm_options import EfficientCourseLLMClient
    if isinstance(client, EfficientCourseLLMClient):
        client.reasoning_effort = 'low'
    planning_started = time.monotonic()
    for attempt in range(2):
        result = client.chat(messages=messages, tools=[tool], tool_choice='required',
                             limits={**request.limits, 'case_timeout_sec': max(1, int(remaining - (time.monotonic() - planning_started)))})
        if result.tool_calls and result.tool_calls[0].name == 'record_requirements':
            plan = result.tool_calls[0].arguments
            from course_agent.student_tools.engine import argument_error
            if not argument_error(plan, schema) and not plan.get('_raw_arguments'):
                if not 1 <= len(plan['items']) <= 12 or plan['unsupported_requirements']:
                    raise ValueError('Request requires the general planner')
                for item in plan['items']:
                    if not 1 <= item['quantity'] <= 100 or not item['conditions']:
                        raise ValueError('Invalid or unconstrained item')
                return plan
        messages.append({'role': 'user', 'content': 'Return one complete concise record_requirements call. Include all requested items.'})
    raise ValueError('Could not parse requirements')


def shopping_step(agent, request, state, new_results):
    from course_agent.student_tools.engine import safe_calls, dispatch, has_error, dumps
    required = {'get_user_info', 'sort_products', 'get_product_details', 'calculate_transport_time',
                'add_product_to_cart', 'delete_product_from_cart', 'get_cart_info'}
    if not required <= set(agent._tool_names(request)):
        return None
    data = state.setdefault('shopping', {'products': {}, 'delivery': {}, 'stage': 'load',
                                         'query': request.observation.get('query', ''),
                                         'initial_cart': request.observation.get('cart', {})})
    if data.get('disabled'):
        return None
    deadline = float(request.limits.get('case_timeout_sec', 300))
    remaining = deadline - (time.monotonic() - state['started']) - 25
    if remaining <= 5:
        return None

    def send(proposed):
        calls, error = safe_calls(request, proposed)
        if not calls:
            raise ValueError(error or 'Tool call limit prevents dispatch')
        return dispatch(request, state, calls)

    try:
        if has_error(new_results):
            raise ValueError('A shopping tool failed; inspect the tool result')
        for row in new_results:
            name, value = row.get('tool_name'), row.get('result', {})
            if not isinstance(value, dict):
                continue
            if name == 'get_user_info':
                data['profile'] = value
            elif name == 'sort_products' and 'catalog' not in data:
                data['catalog'] = value.get('sorted_product_ids', [])
            elif name == 'get_product_details':
                data['products'].update({p['product_id']: p for p in value.get('products', [])})
            elif name == 'calculate_transport_time':
                pid = row.get('tool_arguments', {}).get('product_id')
                days = value.get('estimated_delivery_days')
                if pid and isinstance(days, (int, float)):
                    data['delivery'][pid] = days
            elif name == 'get_cart_info':
                data['cart'] = value.get('cart', value)
        if request.step == 0:
            return send([LLMToolCall('get_user_info', {}), LLMToolCall('sort_products', {'sort_by': 'price', 'order': 'asc'})])
        if not data.get('profile') or not data.get('catalog'):
            raise ValueError('Missing profile or complete catalog ordering')
        if data['profile'].get('coupons'):
            raise ValueError('Coupon optimization requires the general planner')
        missing = [pid for pid in data['catalog'] if pid not in data['products']]
        if missing:
            # Actual reads still go through the supplied environment and call caps.
            return send([LLMToolCall('get_product_details', {'product_ids': missing[i:i+35]})
                         for i in range(0, min(len(missing), 175), 35)])
        if 'plan' not in data:
            data['plan'] = extract_plan(agent, request, data['profile'], list(data['products'].values()), remaining)
            state['history'].append({'role': 'assistant', 'content': 'Parsed requirements: ' + dumps(data['plan'])})
            groups = []
            for item in data['plan']['items']:
                group = [p for p in data['products'].values()
                         if int(p.get('stock_quantity', 0)) >= item['quantity']
                         and profile_match(p, item, data['profile'])
                         and all(matches(p, c) for c in item['conditions'])]
                if not group:
                    raise ValueError('No candidate for ' + item['label'] + '; recheck the interpreted conditions')
                groups.append(sorted(group, key=lambda p: (cents(p['price']), p['product_id'])))
            data['groups'] = groups
        plan = data['plan']
        if 'chosen' not in data:
            need_delivery = list(dict.fromkeys(p['product_id'] for item, group in zip(plan['items'], data['groups'])
                if item['delivery_operator'] != 'none' for p in group if p['product_id'] not in data['delivery']))
            if need_delivery:
                address = data['profile'].get('shipping_addresses', {})
                if not isinstance(address, dict) or not address.get('province'):
                    raise ValueError('Missing province for delivery verification')
                return send([LLMToolCall('calculate_transport_time', {'product_id': pid,
                    'destination_address': address['province'].lower()}) for pid in need_delivery[:5]])
            groups = []
            for item, group in zip(plan['items'], data['groups']):
                op = item['delivery_operator']
                if op != 'none':
                    group = [p for p in group if matches({'days': data['delivery'][p['product_id']]},
                        {'field': 'days', 'op': op, 'value': item['delivery_days']})]
                if not group:
                    raise ValueError('No delivery-feasible candidate for ' + item['label'])
                groups.append(group)
            quantities = [i['quantity'] for i in plan['items']]
            lower = cents(plan['budget_min'])
            upper = None if plan['budget_max'] is None else cents(plan['budget_max'])
            chosen = choose_cart(groups, quantities, lower, upper)
            data['budget_feasible'] = chosen is not None
            if chosen is None:
                chosen = choose_cart(groups, quantities)
            if chosen is None:
                raise ValueError('No stock-feasible cart')
            data['cost'], data['chosen'] = chosen
            desired = Counter()
            for pid, quantity in zip(data['chosen'], quantities):
                desired[pid] += quantity
            data['desired'] = dict(desired)
            todo = []
            initial = data['initial_cart']
            if initial.get('used_coupons'):
                raise ValueError('Existing coupons require general cart reconciliation')
            for item in initial.get('items', []):
                todo.append(LLMToolCall('delete_product_from_cart', {'product_id': item['product_id'], 'quantity': item['quantity']}))
            todo += [LLMToolCall('add_product_to_cart', {'product_id': pid, 'quantity': qty}) for pid, qty in desired.items()]
            data['todo'] = todo
        if data['todo']:
            calls, error = safe_calls(request, data['todo'])
            if not calls:
                raise ValueError(error or 'Cannot dispatch cart changes')
            data['todo'] = data['todo'][len(calls):]
            return dispatch(request, state, calls)
        if 'cart' not in data:
            return send([LLMToolCall('get_cart_info', {})])
        cart = data['cart']
        actual = Counter()
        for item in cart.get('items', []):
            actual[item['product_id']] += item['quantity']
        total = cart.get('summary', {}).get('total_price')
        if dict(actual) != data['desired'] or total is None or cents(total) != data['cost']:
            raise ValueError('Observed cart differs from computed plan; reconcile before finishing')
        items = [{'name': data['products'][pid]['name'], 'quantity': qty,
                  'unit_price': data['products'][pid]['price']} for pid, qty in data['desired'].items()]
        note = ('The requested budget is satisfied.' if data['budget_feasible'] else
                'No cart meets the requested budget under the interpreted constraints. This is the cheapest otherwise-feasible cart.')
        return AgentResponse.final(request.request_id, 'Verified cart: ' + dumps(items)
            + f' Total: {total}. No coupons applied. ' + note
            + ' All catalog products were checked against the interpreted item conditions and profile; delivery was checked with the environment tools where requested.')
    except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
        data['disabled'] = True
        state['history'].append({'role': 'user', 'content': 'Structured planner needs revision: ' + str(exc)
            + '. Continue with the supplied tools and original task. Do not assume the cart is complete.'})
        return None
