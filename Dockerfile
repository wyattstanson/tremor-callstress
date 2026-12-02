# The hosted read-only build of Tremor.
#
# ONE PROCESS, ONE RUNTIME. Every route in the Next app prerenders, so the
# UI exports to static files and FastAPI serves them beside its own routes.
# That removes Node from the running container entirely and removes the
# proxy hop with it: /api is genuinely same-origin rather than rewritten
# into place, so the baked-rewrite trap that costs a confusing round of 404s
# locally cannot happen here at all.
#
# WHAT IS NOT INSTALLED. torch, transformers, faster-whisper and librosa.
# Every one is imported lazily inside the function that uses it, and in
# public mode none of those functions is reachable — transcription is
# refused at the edge, and the study that needed FinBERT already ran, its
# results shipping as CSVs in out_real/. See the `public` extra in
# pyproject.toml. The Stack view probes honestly and reports them absent,
# which is the truth about this container.

# ---- 1. export the UI --------------------------------------------------- #
# Pinned to a patch version, not a floating major: a build that cannot be
# reproduced next month is one whose failure nobody can bisect. Bump these
# deliberately.
FROM node:24.22.3-bookworm-slim AS web

WORKDIR /build
# package files first: this layer is cached until a dependency changes,
# which is far less often than the source does.
COPY web/package.json web/package-lock.json* ./
# No install scripts. The export needs none (Next's compiler ships as
# prebuilt optional packages), and transformers.js depends on
# onnxruntime-node, whose postinstall can fetch binaries from NuGet for a
# Node runtime this image never runs. Skipping them keeps the build offline
# after the registry, and keeps a dependency's script out of it.
RUN npm ci --no-audit --no-fund --ignore-scripts

COPY web/ ./
# TREMOR_EXPORT drops the rewrite (unsupported in an export, and unnecessary
# when FastAPI serves both) and writes static files to out/. The prebuild
# step copies the ONNX runtime the Live page's in-browser Whisper loads into
# public/ort/, so the page never pulls that code from a CDN.
ENV TREMOR_EXPORT=1
RUN npm run build && test -f out/index.html

# ---- 2. the service ----------------------------------------------------- #
FROM python:3.13.18-slim-bookworm AS runtime

# Unbuffered so container logs appear as they happen rather than at exit;
# no .pyc because the filesystem is read-only in spirit and they only add
# layer size.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TREMOR_PUBLIC=1 \
    PORT=8080

WORKDIR /app

# Exactly the `public` list, and the project runs from source. NOT
# `pip install ".[public]"`: an extra adds to a project's base dependencies,
# it never replaces them, so that command installed torch, transformers,
# faster-whisper and librosa as well. The first live deploy did exactly
# that — /api/health reported every model present and took 22 seconds to
# import them, on a 512 MB instance. The script reads the list out of
# pyproject.toml, so there is still one place to change it.
#
# Dependencies before source, so editing the code does not reinstall them.
COPY pyproject.toml ./
COPY scripts/public_requirements.py scripts/
RUN python scripts/public_requirements.py > /tmp/requirements-public.txt \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /tmp/requirements-public.txt \
    && rm /tmp/requirements-public.txt
COPY callstress/ callstress/
COPY platform_api/ platform_api/
# Not installed, so it has to be findable. uvicorn puts its working directory
# on sys.path already; this covers anything else run in the container.
ENV PYTHONPATH=/app
# The completed study. This is the data the hosted build serves; nothing in
# the container recomputes it.
COPY out_real/ out_real/
COPY --from=web /build/out web/out

# Not root. Nothing here needs to write to the image, and a process that
# cannot is one fewer thing to reason about after a bad day.
RUN useradd --system --create-home --uid 10001 tremor \
    && chown -R tremor:tremor /app
USER tremor

EXPOSE 8080

# The platform's own probe, so an unhealthy container is one whose study
# will not load rather than one whose socket happens to be open.
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/api/mode', timeout=5)"

# Shell form so $PORT expands: hosts assign it rather than letting the image
# choose. One worker on purpose — the TTL cache is per-process, and a second
# worker would double the upstream requests it exists to prevent.
CMD uvicorn platform_api.api:app --host 0.0.0.0 --port ${PORT} --workers 1
