"""Per-instance cache of successful, identical FreeFEM solver results."""

from copy import deepcopy
import math


class ExactFreeFEMCache:
    def __init__(self, simulator):
        self.simulator = simulator
        self.results = {}
        self.last_cache_hit = False
        self.hits = 0
        self.solver_calls = 0

    def run_simulation(self, template_name, params):
        self.last_cache_hit = False
        try:
            if set(params) & {"__figprefix", "figprefix", "__ff_args", "__timeout_s", "timeout_s"}:
                raise ValueError("FreeFEM call options are not cacheable")
            key = (
                template_name,
                tuple(sorted((name, float(value).hex()) for name, value in params.items())),
            )
            if not all(math.isfinite(float(value)) for value in params.values()):
                key = None
        except (TypeError, ValueError, OverflowError):
            key = None

        if key is not None and key in self.results:
            self.last_cache_hit = True
            self.hits += 1
            return deepcopy(self.results[key])

        self.solver_calls += 1
        result = self.simulator.run_simulation(template_name, params)
        if (
            key is not None
            and isinstance(result, dict)
            and result.get("success") is True
            and not any(term in name.lower() for name in result for term in ("cpu", "time", "duration", "elapsed"))
            and all(
                math.isfinite(float(value))
                for value in result.values()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            )
        ):
            self.results[key] = deepcopy(result)
        return result
