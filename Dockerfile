FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive

# --------------------------
# 1. Install system packages
# --------------------------
RUN apt-get update && apt-get install -y \
    git curl sudo python3 python3-pip python3-dev \
    openvswitch-switch \
    net-tools iproute2 iputils-ping \
    default-jre default-jdk \
    build-essential \
    lsb-release software-properties-common \
    && rm -rf /var/lib/apt/lists/*


# --------------------------
# 2. Install Python packages
# --------------------------
# Build this image from the repository root with:
#   docker build -f server/Dockerfile -t cpp-server .
# The root build context is required because ROSS artifact scripts and
# visualizations.py live outside the server/ directory.
COPY /server/requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --upgrade pip && \
    pip3 install --no-cache-dir -r /tmp/requirements.txt

# --------------------------
# 3. Copy repository artifacts needed by the server image
# --------------------------
WORKDIR /app

COPY . /app/

# Everything below is derived from files already copied from the ./server build
# context. This avoids Docker cache-key failures when root-level tests/ or
# visualizations.py are not part of the build context.
RUN mkdir -p /app/scripts /app/tests /app/traces && \
    if [ -d /app/server/scripts ]; then cp -a /app/server/scripts/. /app/scripts/; fi && \
    if [ -d /app/server/tests ]; then cp -a /app/server/tests/. /app/tests/; fi && \
    if [ -f /app/server/visualizations.py ]; then cp /app/server/visualizations.py /app/visualizations.py; fi && \
    if [ -f /app/server/traces ]; then cp -a /app/server/traces/. /app/traces/; fi

# Let main_server.py keep its existing imports (e.g., topology_server) while
# artifact scripts can import server.* modules from the /app repository layout.
ENV PYTHONPATH=/app/server:/app

ENV FLASK_PORT=8080

EXPOSE 8080
# --------------------------
# 4. Run the server from /app/server so existing relative data/traces paths work
# --------------------------
WORKDIR /app/server
CMD ["python3", "-u", "main_server.py"]
