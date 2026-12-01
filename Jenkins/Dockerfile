# Custom Jenkins image with the Docker CLI installed inside it.
# Jenkins itself doesn't ship with `docker` -- it needs the CLI to run
# `docker build` / `docker run` commands as part of the pipeline, talking to
# the HOST machine's Docker Desktop engine (via the mounted docker socket in
# docker-compose.yaml). This is called "Docker-outside-of-Docker" (DooD).

FROM jenkins/jenkins:lts-jdk17

USER root

# Install the Docker CLI (client only -- the actual Docker daemon is the host's
# Docker Desktop, reached via the socket mounted in docker-compose.yaml)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gnupg && \
    install -m 0755 -d /etc/apt/keyrings && \
    curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc && \
    chmod a+r /etc/apt/keyrings/docker.asc && \
    echo \
        "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian \
        $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
        > /etc/apt/sources.list.d/docker.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends docker-ce-cli && \
    rm -rf /var/lib/apt/lists/*

# Let the jenkins user run docker commands (the socket is mounted with host permissions;
# this just ensures the jenkins user is in a docker-capable group)
RUN groupadd -f docker && usermod -aG docker jenkins

USER jenkins
