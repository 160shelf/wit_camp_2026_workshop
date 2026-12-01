"""Where the model comes from: the workshop's Modal deployments (OpenAI-compatible, bearer token).

The model is reached through LiteLLM and configured by environment variables, so the agent and the
LLM judge follow whichever deployment was picked. The setup cell of the notebook calls
``pick_backend``; CI and scripts set ``MODAL_URL`` and ``WORKSHOP_TOKEN`` (``configure_from_env``)
or call ``use_modal`` directly. The optional self-deployed server (instructor repo) imports the
names it shares with the clients from here, so this module uses the standard library only.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

# Shared with the optional self-deployed server (instructor repo). They only apply to that path
# (a small model on one L4 GPU); the workshop's managed endpoint serves Qwen3.6 35B A3B under the
# endpoint's own name, which ``served_model`` asks for.
HF_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
MODAL_SERVED_MODEL = "concierge-small"
MODAL_APP_NAME = "concierge-workshop-model"
TOKEN_SECRET_NAME = "concierge-workshop-token"
TOKEN_ENV = "WORKSHOP_TOKEN"

AGENT_MODEL_ENV = "CONCIERGE_MODEL"
JUDGE_MODEL_ENV = "CONCIERGE_JUDGE_MODEL"
BACKEND_ENV = "WORKSHOP_BACKEND"
MODAL_URL_ENV = "MODAL_URL"
MODAL_MODEL_ENV = "MODAL_MODEL"
HEALTH_TIMEOUT_S = 10
# Where MODAL_URL and WORKSHOP_TOKEN can be kept for local runs, first one first: ``.env`` at the
# repo root (git-ignored, never exported to the student repo), then a file outside the repo.
LOCAL_ENV_FILES = (
    Path(__file__).resolve().parents[1] / ".env",
    Path.home() / ".config" / "workshop" / "modal.env",
)

NOT_CONFIGURED = (
    f"No model backend is configured. In the notebook, run the setup cell (section 0) first. "
    f"Elsewhere, set {MODAL_URL_ENV} and {TOKEN_ENV}, or set {AGENT_MODEL_ENV} to a LiteLLM model "
    f"string."
)
NO_ENDPOINT_ANSWERED = (
    "None of the workshop model endpoints answered. If the endpoint is starting up it answers "
    '503 "no upstreams available" for a minute or two: wait a minute, then run this cell again. '
    "If it keeps failing, check the token and raise a hand."
)
NO_TOKEN = "No workshop token given. Run this cell again and paste the token from the slide."


def agent_model() -> str:
    """Return the LiteLLM model string the agent uses.

    :return: the configured model.
    :raises RuntimeError: when no backend was configured.
    """
    model = os.environ.get(AGENT_MODEL_ENV)
    if not model:
        raise RuntimeError(NOT_CONFIGURED)
    return model


def judge_model() -> str:
    """Return the LiteLLM model string the LLM judge uses.

    :return: the configured judge model, falling back to the agent model.
    :raises RuntimeError: when no backend was configured.
    """
    return os.environ.get(JUDGE_MODEL_ENV) or agent_model()


def load_env_file(*paths: Path) -> bool:
    """Read ``KEY=VALUE`` lines (``export`` and quotes allowed) into the environment.

    Used when the notebook runs locally instead of in Colab. Values already set win: a variable
    exported in the shell beats the files, and an earlier file beats a later one.

    :param paths: the files to read; ``LOCAL_ENV_FILES`` when none are given.
    :return: True when at least one file exists and was read.
    """
    found = False
    for path in paths or LOCAL_ENV_FILES:
        if not path.is_file():
            continue
        found = True
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.removeprefix("export ").split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
    return found


# Why the last ``served_model`` call for each URL gave None, so a failure can say what went wrong.
LAST_PROBE: dict[str, str] = {}


def _http_reason(code: int) -> str:
    if code in (401, 403):
        return (f"token refused (HTTP {code}): a proxy token only works for endpoints in the Modal "
                "workspace that created it")
    if code == 503:
        return "starting up (HTTP 503): wait a minute, then run this cell again"
    return f"HTTP {code}"


def served_model(base_url: str, token: str) -> str | None:
    """Ask the deployment which model it serves.

    The optional self-deployed server (instructor repo) serves ``MODAL_SERVED_MODEL``; a Modal managed
    endpoint serves the endpoint's name. Asking means the notebook works with either.

    :param base_url: deployment URL, without the ``/v1`` suffix.
    :param token: the workshop token.
    :return: the served model name, or None when the deployment is down or rejects the token.
        A managed endpoint that is still cold-starting answers 503, which also gives None.
    """
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/models", headers={"Authorization": f"Bearer {token}"}
    )
    try:
        with urllib.request.urlopen(request, timeout=HEALTH_TIMEOUT_S) as response:
            served = [m["id"] for m in json.load(response)["data"]]
    except urllib.error.HTTPError as error:
        LAST_PROBE[base_url] = _http_reason(error.code)
        return None
    except urllib.error.URLError as error:
        LAST_PROBE[base_url] = f"could not connect ({error.reason})"
        return None
    except TimeoutError:
        LAST_PROBE[base_url] = f"no answer within {HEALTH_TIMEOUT_S} s"
        return None
    except (KeyError, ValueError):
        LAST_PROBE[base_url] = "answered, but not with a model list"
        return None
    LAST_PROBE.pop(base_url, None)
    if MODAL_SERVED_MODEL in served:
        return MODAL_SERVED_MODEL
    return served[0] if served else None


def modal_is_up(base_url: str, token: str) -> bool:
    """Check that the Modal deployment answers and accepts the token.

    :param base_url: deployment URL, without the ``/v1`` suffix.
    :param token: the workshop token.
    :return: True when ``/v1/models`` lists a model.
    """
    return served_model(base_url, token) is not None


def use_modal(base_url: str, token: str, model: str | None = None) -> str:
    """Point agent and judge at the Modal deployment.

    :param base_url: deployment URL, without the ``/v1`` suffix.
    :param token: the workshop token.
    :param model: the served model name; asked from the deployment when not given.
    :return: the agent model string.
    """
    model = model or os.environ.get(MODAL_MODEL_ENV) or served_model(base_url, token)
    os.environ["OPENAI_BASE_URL"] = f"{base_url.rstrip('/')}/v1"
    os.environ["OPENAI_API_KEY"] = token
    os.environ[AGENT_MODEL_ENV] = os.environ[JUDGE_MODEL_ENV] = (
        f"openai/{model or MODAL_SERVED_MODEL}"
    )
    _forget_cached_agent()
    return agent_model()


def _forget_cached_agent() -> None:
    """Drop the agent ``concierge_agent.agent`` built for the previous model, if it built one.

    ``root_agent`` is built on first use and then kept. After a switch to an endpoint that serves
    another model name, the kept agent would still call the old model, so it is removed and the
    next use builds it again with the new one.
    """
    module = sys.modules.get("concierge_agent.agent")
    if module is not None:
        module.__dict__.pop("root_agent", None)


def configure_from_env() -> None:
    """Use the Modal deployment when ``MODAL_URL`` and ``WORKSHOP_TOKEN`` are set and no model was
    chosen explicitly. This is how CI and fresh pytest processes pick up the backend."""
    url, token = os.environ.get(MODAL_URL_ENV), os.environ.get(TOKEN_ENV)
    if url and token and AGENT_MODEL_ENV not in os.environ:
        use_modal(url, token)


def pick_backend(modal_urls: list[str], token: str | None) -> tuple[str, str]:
    """Choose the first Modal deployment that answers, primary first.

    A URL that does not answer (down, cold-starting, or a placeholder) is skipped.

    :param modal_urls: Modal deployment URLs, primary first.
    :param token: the workshop token.
    :return: a short backend label (also stored in ``WORKSHOP_BACKEND``) and the agent model.
    :raises RuntimeError: when no token was given or no deployment answered; the message says what
        to do and is meant to be shown to students as it is.
    """
    if not token:
        raise RuntimeError(NO_TOKEN)
    LAST_PROBE.clear()
    for url in modal_urls:
        served = served_model(url, token)
        if served:
            label, model = f"modal ({url})", use_modal(url, token, served)
            os.environ[BACKEND_ENV] = label
            return label, model
    details = "".join(f"\n  - {url}: {LAST_PROBE[url]}" for url in modal_urls if url in LAST_PROBE)
    raise RuntimeError(NO_ENDPOINT_ANSWERED + details)
