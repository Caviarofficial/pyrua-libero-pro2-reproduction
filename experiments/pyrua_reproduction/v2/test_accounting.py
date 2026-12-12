from accounting import call_cost

def test_cached_and_reasoning_not_double_counted():
 r=call_cost({'input_tokens':1000,'output_tokens':100,'input_tokens_details':{'cached_tokens':500},'output_tokens_details':{'reasoning_tokens':80}})
 assert abs(r['estimated_paper_usd']-0.0105)<1e-12
 assert r['output_tokens']==100 and r['reasoning_output_tokens']==80

def test_cache_write_and_per_call_long_threshold():
 base={'input_tokens':272000,'output_tokens':10,'input_tokens_details':{'cached_tokens':1000,'cache_write_tokens':1000}}
 r=call_cost(base);assert not r['long_context_surcharge'];assert r['ordinary_input_tokens']==270000
 long=call_cost({**base,'input_tokens':272001});assert long['long_context_surcharge'];assert abs(long['estimated_paper_usd']-((270001*10+1000+12500)*2+10*50*1.5)/1e6)<1e-12

def test_incomplete_usage_is_unknown():
 assert not call_cost(None)['complete']
 assert not call_cost({'input_tokens':10})['complete']
