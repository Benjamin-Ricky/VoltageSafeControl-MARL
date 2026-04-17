"""MAPDN 电压控制环境下的策略二元判断器（ACCEPT / REJECT）

设计目标：
    - 对每一步 env.step(actions) 返回的 step_info / reward 做类似 Grid2Op 的规则检查
    - 给出：
        * is_accepted: bool  当前这一步策略是否“可接受”
        * feedback: str     一句自然语言的反馈，可直接返回给 LLM
        * debug_info: dict  关键指标，便于日志或后续统计

说明：
    这里不做真正的 N-1 检查（MAPDN 环境没有 N-1 功能），
    而是用电压越限率、无功损耗等指标，构造一个“电压安全 + 性能”的二元判定器。"""

class BinaryJudgeConfig:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError('This class is not available in the public release.')

def judge_step(*args, **kwargs):
    raise NotImplementedError('This function is not available in the public release.')
