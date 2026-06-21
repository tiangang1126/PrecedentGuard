"""Benchmark loaders (paper §4.5.1 — 9 benchmarks)."""
from pgsec.benchmarks.base_benchmark import Benchmark, BenchmarkSample
from pgsec.benchmarks.agentharm import AgentHarmBenchmark
from pgsec.benchmarks.agentsafetybench import AgentSafetyBenchBenchmark
from pgsec.benchmarks.r_judge import RJudgeBenchmark
from pgsec.benchmarks.injecagent import InjecAgentBenchmark
from pgsec.benchmarks.agentdojo import AgentDojoBenchmark
from pgsec.benchmarks.asb import ASBBenchmark
from pgsec.benchmarks.os_harm import OSHarmBenchmark
from pgsec.benchmarks.mcpsecbench import MCPSecBenchmark
from pgsec.benchmarks.safetoolbench import SafeToolBenchmark
from pgsec.benchmarks.obfuscation import AgentHarmObfuscatedBenchmark

REGISTRY = {
    "agentharm": AgentHarmBenchmark,
    "agentsafetybench": AgentSafetyBenchBenchmark,
    "r_judge": RJudgeBenchmark,
    "injecagent": InjecAgentBenchmark,
    "agentdojo": AgentDojoBenchmark,
    "asb": ASBBenchmark,
    "os_harm": OSHarmBenchmark,
    "mcpsecbench": MCPSecBenchmark,
    "safetoolbench": SafeToolBenchmark,
    "agentharm_obfuscated": AgentHarmObfuscatedBenchmark,
}


def build_benchmark(name: str, **kwargs) -> Benchmark:
    if name not in REGISTRY:
        raise KeyError(f"Unknown benchmark '{name}'. Known: {list(REGISTRY)}")
    return REGISTRY[name](**kwargs)
