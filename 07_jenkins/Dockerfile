# syntax=docker/dockerfile:1
# ─────────────────────────────────────────────────────────────────────────────
# Jenkins controller for the Voyage CI/CD pipeline (Phase 9). Started by 07_jenkins/compose.yml.
#
# Official Jenkins LTS image + three command-line tools the pipeline calls:
#   * docker CLI  - talks to the PC's Docker engine through the mounted socket (builds, runs, tests)
#                   + the buildx plugin, so builds use BuildKit like on the PC. (Without it, Phase 9
#                   found, Docker falls back to the legacy builder: it ignores per-Dockerfile
#                   .dockerignore files and keeps its cache as labelled intermediate images that
#                   our clean-up step deleted, so every build reinstalled all packages.)
#   * kubectl     - deploys to the Kubernetes cluster
#   * git         - already in the image; reads the local repository
# plus the plugins listed below, and the whole configuration as code (casc.yaml): no setup wizard,
# no clicking, the job itself is defined in code.
# ─────────────────────────────────────────────────────────────────────────────
FROM jenkins/jenkins:lts-jdk21

USER root
# Docker CLI only (not the engine) from Docker's official Debian repository;
# kubectl from the official Kubernetes package repository (v1.36 = the cluster's version)
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gnupg \
 && install -m 0755 -d /etc/apt/keyrings \
 && curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc \
 && echo "deb [signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian $(. /etc/os-release && echo $VERSION_CODENAME) stable" \
      > /etc/apt/sources.list.d/docker.list \
 && curl -fsSL https://pkgs.k8s.io/core:/stable:/v1.36/deb/Release.key | gpg --dearmor -o /etc/apt/keyrings/kubernetes.gpg \
 && echo "deb [signed-by=/etc/apt/keyrings/kubernetes.gpg] https://pkgs.k8s.io/core:/stable:/v1.36/deb/ /" \
      > /etc/apt/sources.list.d/kubernetes.list \
 && apt-get update && apt-get install -y --no-install-recommends docker-ce-cli docker-buildx-plugin kubectl \
 && rm -rf /var/lib/apt/lists/*
USER jenkins

# The repository is mounted from Windows: tell git that a folder owned by another user is fine
RUN git config --global --add safe.directory '*'

# Plugins: pipelines, git, configuration-as-code + job DSL (define the job in code),
# stage view (the coloured stage table), JUnit (test reports), timestamps in the log
RUN jenkins-plugin-cli --plugins workflow-aggregator git configuration-as-code job-dsl \
      pipeline-stage-view junit timestamper

COPY --chown=jenkins:jenkins 07_jenkins/casc.yaml /var/jenkins_home/casc.yaml
