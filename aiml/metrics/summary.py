import typing as t
from t import Optional

def metric_summary(
        values, 
        metric_names:t.List[str], 
        unit_names:t.List[str], 
        round_ndigits:Optional[t.List[int]], 
        separator='\t'
        ) -> str:
    assert len(metric_names) == len(unit_names), f'number of metrics {len(metric_names)} not match with unit names {len(unit_names)}'

    names = [metric + "(" + unit + "): " for metric, unit in zip(metric_names, unit_names)]
    if not round_ndigits:
        round_ndigits = [2] # 默认rounding到小数点后两位
    
    vals = [round(value, round_ndigit) if round_ndigit is not None else value \
            for value, round_ndigit in zip(values, round_ndigits)]

    assert len(vals) == len(names), f'number of values {len(vals)} not match with metrics {len(names)}'
    name_value_pairs = [name+str(val) for name, val in zip(names, vals)]

    return separator.join(name_value_pairs)