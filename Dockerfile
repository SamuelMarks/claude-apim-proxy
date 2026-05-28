FROM python:3.11-alpine

# Install OpenConnect and networking tools
RUN apk add --no-cache openconnect iptables iproute2 net-tools curl

WORKDIR /app

# Install Python dependencies for the proxy and pexpect for the interactive wrapper
RUN pip install --no-cache-dir fastapi uvicorn httpx python-dotenv pexpect

# Copy the entrypoint script
COPY entrypoint.sh /app/
RUN chmod +x /app/entrypoint.sh

EXPOSE 8000

# We will mount the proxy script in via docker-compose, but we can also set the entrypoint
ENTRYPOINT ["/app/entrypoint.sh"]
