# Build from a clone of this repository:
#   docker build -t sherlock .

FROM python:3.12-slim-bookworm

ENV SHERLOCK_ENV=docker

LABEL org.label-schema.vcs-url="https://github.com/JelyFishhhhhh/sherlock" \
      org.label-schema.name="Sherlock"

RUN --mount=type=bind,source=.,target=/src,rw pip3 install --no-cache-dir /src

WORKDIR /sherlock

ENTRYPOINT ["sherlock"]
