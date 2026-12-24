import functools
import time
from .langfuse_client import langfuse_client


def _clean_input(*args, **kwargs):
    cleaned_args = list(args)
    if cleaned_args and hasattr(cleaned_args[0], "__dict__") and not isinstance(
        cleaned_args[0], (str, int, float, bool, list, dict)
    ):
        cleaned_args = cleaned_args[1:]

    if not kwargs and len(cleaned_args) == 1:
        val = cleaned_args[0]
        if isinstance(val, (str, int, float, bool, list, dict)):
            return val

    res = {}
    if cleaned_args:
        res["args"] = cleaned_args if len(cleaned_args) > 1 else cleaned_args[0]
    if kwargs:
        res.update(kwargs)
    return res if res else None


def observe_span(name=None, as_type="span", name_fn=None):
    """
    Decorator ghi nhận chi tiết spans (orchestrator, kev_9b, agent, tool, guardrail) vào Langfuse.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if not langfuse_client:
                return func(*args, **kwargs)

            span_name = name
            if name_fn:
                try:
                    span_name = name_fn(*args, **kwargs)
                except Exception:
                    span_name = name or func.__name__
            elif not span_name:
                span_name = func.__name__

            span_input = _clean_input(*args, **kwargs)
            t0 = time.perf_counter()
            try:
                with langfuse_client.start_as_current_observation(
                    name=span_name,
                    as_type=as_type,
                    input=span_input,
                ) as obs:
                    result = func(*args, **kwargs)
                    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
                    if obs and hasattr(obs, "update"):
                        obs.update(output=result, metadata={"elapsed_ms": elapsed_ms})
                    return result
            except Exception as e:
                try:
                    current_obs = langfuse_client._get_current_otel_span()
                    if current_obs and hasattr(current_obs, "update"):
                        current_obs.update(level="ERROR", status_message=str(e))
                except Exception:
                    pass
                raise

        return wrapper

    return decorator


def observe_generation(name=None):
    """
    Decorator ghi nhận chi tiết LLM generation (model, tham số, latency, token usage) vào Langfuse.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if not langfuse_client:
                return func(*args, **kwargs)

            model_name = "llm"
            model_params = {}
            if args and hasattr(args[0], "model"):
                model_name = getattr(args[0], "model", "llm")
            if args and hasattr(args[0], "config") and isinstance(args[0].config, dict):
                model_params = {k: v for k, v in args[0].config.items() if k not in ["model"]}

            gen_name = name or model_name
            gen_input = _clean_input(*args, **kwargs)
            t0 = time.perf_counter()

            try:
                with langfuse_client.start_as_current_observation(
                    name=gen_name,
                    as_type="generation",
                    model=model_name,
                    model_parameters=model_params if model_params else None,
                    input=gen_input,
                ) as obs:
                    result = func(*args, **kwargs)
                    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
                    if obs and hasattr(obs, "update"):
                        update_kwargs = {
                            "output": result,
                            "metadata": {"elapsed_ms": elapsed_ms},
                        }
                        if isinstance(result, dict) and "_usage" in result:
                            update_kwargs["usage_details"] = result.pop("_usage")
                        obs.update(**update_kwargs)
                    return result
            except Exception as e:
                try:
                    current_obs = langfuse_client._get_current_otel_span()
                    if current_obs and hasattr(current_obs, "update"):
                        current_obs.update(level="ERROR", status_message=str(e))
                except Exception:
                    pass
                raise

        return wrapper

    return decorator


def flush_observations():
    """Đẩy toàn bộ pending traces lên Langfuse khi kết thúc request."""
    if langfuse_client:
        try:
            langfuse_client.flush()
        except Exception:
            pass
