from copy import deepcopy

from course_agent.protocol import AgentRequest
from course_agent.runtime import LLMResult, LLMToolCall
from course_agent.student_agent import StudentAgent
from course_agent.student_tools.shopping import choose_cart, matches, profile_match


def product(pid, price, stock=20, **kwargs):
    return {'product_id': pid, 'price': price, 'stock_quantity': stock,
            'name': "Men's Training Tee", 'size': 'L', 'target_demographic': 'Men', **kwargs}


def test_budget_optimizer_finds_combination_above_lower_bound():
    groups = [[product('a', 10), product('b', 17)], [product('c', 5), product('d', 9)]]
    assert choose_cart(groups, [1, 1], 2500, 2600) == (2600, ['b', 'd'])
    assert choose_cart(groups, [1, 1], 2700, 3000) is None
    assert choose_cart(groups, [1, 1]) == (1500, ['a', 'c'])


def test_shared_product_stock_is_enforced_across_item_groups():
    scarce = product('shared', 5, stock=1)
    assert choose_cart([[scarce, product('other', 8)], [scarce]], [1, 1]) == (1300, ['other', 'shared'])
    assert choose_cart([[product('p', 1.15)], [product('q', 2.1)]], [3, 2]) == (765, ['p', 'q'])


def test_comparisons_preserve_strict_boundaries_and_nested_review_counts():
    p = {'rating': {'distribution': {'5_star': 350}}, 'price': 12.5}
    assert not matches(p, {'field': 'rating.distribution.5_star', 'op': '>', 'value': 350})
    assert matches(p, {'field': 'rating.distribution.5_star', 'op': '>=', 'value': 350})
    assert not matches(p, {'field': 'missing', 'op': '!=', 'value': 4})
    assert not matches({'target_demographic': 'Women'}, {'field': 'target_demographic', 'op': 'contains', 'value': 'Men'})


def test_profile_defaults_yield_to_explicit_size_and_gender_requirements():
    profile = {'demographics': {'gender': 'Male'}, 'body_profile': {'standard_sizes': {'tops': 'L', 'bottoms': 'XL', 'shoes': '44'}}}
    assert not profile_match(product('p', 10, name='Running Shoes', size='43'), {'conditions': []}, profile)
    explicit = {'conditions': [{'field': 'size', 'op': '==', 'value': '43'}]}
    assert profile_match(product('p', 10, name='Running Shoes', size='43'), explicit, profile)
    assert not profile_match(product('p', 10, target_demographic='Women'), {'conditions': []}, profile)
    assert profile_match(product('p', 10, name='Trail Pants', size='XL'), {'conditions': []}, profile)


class PlannerLLM:
    def __init__(self):
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return LLMResult('', [LLMToolCall('record_requirements', {
            'items': [{'label': 'highly rated item', 'quantity': 1,
                       'conditions': [{'field': 'rating.average_score', 'op': '>', 'value': 4.5}],
                       'delivery_operator': 'none', 'delivery_days': 0}],
            'budget_min': 0, 'budget_max': None, 'unsupported_requirements': []})])


def test_tool_backed_catalog_plan_is_verified_before_final_answer():
    llm = PlannerLLM()
    agent = StudentAgent(llm)
    tool_names = ['get_user_info', 'sort_products', 'get_product_details', 'calculate_transport_time',
                  'add_product_to_cart', 'delete_product_from_cart', 'get_cart_info']
    tools = [{'name': n, 'parameters': {'type': 'object'}} for n in tool_names]
    results = []
    def request(step):
        return AgentRequest(str(step), 'case', 'deepplanning', 'test', step, 'Shop',
            {'query': 'Buy one item rated above 4.5.', 'domain_policy': 'Minimize total price.',
             'level': 1, 'cart': {'items': []}, 'tool_results': deepcopy(results)}, tools, {})
    def result(name, value):
        results.append({'tool_name': name, 'ok': True, 'result': value})
    assert agent.respond(request(0)).kind == 'tool_calls'
    result('get_user_info', {'demographics': {'gender': 'Male'}, 'body_profile': {'standard_sizes': {'tops': 'L'}}})
    result('sort_products', {'sorted_product_ids': ['cheap', 'good']})
    assert agent.respond(request(1)).tool_name == 'get_product_details'
    result('get_product_details', {'products': [product('cheap', 9, rating={'average_score': 4.0}), product('good', 12, rating={'average_score': 4.8})]})
    action = agent.respond(request(2))
    assert action.tool_name == 'add_product_to_cart' and action.tool_arguments['product_id'] == 'good'
    result('add_product_to_cart', {'items': [{'product_id': 'good', 'quantity': 1}]})
    assert agent.respond(request(3)).tool_name == 'get_cart_info'
    result('get_cart_info', {'items': [{'product_id': 'good', 'quantity': 1}], 'summary': {'total_price': 12}})
    final = agent.respond(request(4))
    assert final.kind == 'final' and 'Total: 12' in final.content
    assert len(llm.calls) == 1
    assert 'Minimize total price' in str(llm.calls[0][0])
    assert 'Buy one item rated above 4.5' in str(llm.calls[0][0])


def test_price_search_matches_exhaustive_small_catalogs():
    from collections import Counter
    from itertools import product as combinations
    from random import Random
    rng = Random(5102)
    for _ in range(60):
        catalog = [product(str(i), rng.randint(1, 20), stock=rng.randint(1, 4)) for i in range(4)]
        groups = [rng.sample(catalog, rng.randint(1, 4)) for _ in range(3)]
        quantities = [rng.randint(1, 2) for _ in groups]
        lower, upper = rng.randint(0, 20) * 100, rng.randint(21, 80) * 100
        valid = []
        for choice in combinations(*groups):
            counts = Counter()
            cost = 0
            for p, quantity in zip(choice, quantities):
                counts[p['product_id']] += quantity
                cost += p['price'] * quantity * 100
            if lower <= cost <= upper and all(counts[p['product_id']] <= p['stock_quantity'] for p in choice):
                valid.append(cost)
        actual = choose_cart(groups, quantities, lower, upper)
        assert (None if actual is None else actual[0]) == (min(valid) if valid else None)
