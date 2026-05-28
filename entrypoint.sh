#!/bin/sh

echo ""
echo "=================================================================="
echo "Starting OpenConnect VPN..."
echo "=================================================================="

if [ -z "${VPN_SERVER}" ]; then
    echo "ERROR: VPN_SERVER environment variable is not set."
    exit 1
fi

if [ -z "${VPN_USER}" ]; then
    echo "ERROR: VPN_USER environment variable is not set."
    exit 1
fi

# We assume the user mounted their current directory to /app/workspace
cd /app/workspace || { echo "Failed to enter /app/workspace"; exit 1; }

# Start a background watcher that waits for the VPN tunnel to be established
# before starting Uvicorn. This allows OpenConnect to run perfectly in the
# foreground for its interactive MFA prompts.
(
    # Wait until a tun interface is created by OpenConnect
    while ! ip link show | grep -q "tun"; do
        sleep 1
    done

    echo ""
    echo "=================================================================="
    echo "VPN connection detected (tun interface is up)!"
    echo "Starting Claude Proxy..."
    echo "=================================================================="

    # Run Uvicorn in the foreground of this subshell
    exec uvicorn claude_proxy:app --host 0.0.0.0 --port 8000
) &
UVICORN_LAUNCHER_PID=$!

if [ -n "${VPN_PASSWORD}" ] && [ -n "${VPN_MFA}" ]; then
    echo "Using credentials from environment variables..."
    if [ -n "${VPN_GROUP}" ]; then
        printf "%s\n%s\n" "${VPN_PASSWORD}" "${VPN_MFA}" | openconnect --passwd-on-stdin --user="${VPN_USER}" --authgroup="${VPN_GROUP}" "${VPN_SERVER}"
    else
        printf "%s\n%s\n" "${VPN_PASSWORD}" "${VPN_MFA}" | openconnect --passwd-on-stdin --user="${VPN_USER}" "${VPN_SERVER}"
    fi
else
    echo "Connecting to VPN interactively..."
    echo "You will now be prompted for your VPN credentials and MFA."

    # Generate the pexpect python wrapper on the fly to handle the interactive TTY properly
    cat << 'EOF' > /tmp/vpn-wrapper.py
import pexpect
import sys
import getpass
import os

vpn_user = os.environ.get('VPN_USER')
vpn_server = os.environ.get('VPN_SERVER')
vpn_group = os.environ.get('VPN_GROUP')

cmd = f'openconnect --user={vpn_user}'
if vpn_group:
    cmd += f' --authgroup={vpn_group}'
cmd += f' {vpn_server}'

child = pexpect.spawn(cmd, encoding='utf-8')

prompt_state = 0

while True:
    try:
        # Match any of the common AnyConnect prompts
        index = child.expect(['(?i)username:', '(?i)password:', '(?i)response:', '(?i)passcode:', '(?i)challenge:', '(?i)mfa type:', '(?i)mfa code:', pexpect.EOF, pexpect.TIMEOUT], timeout=30)

        if child.before:
            print(child.before, end='')

        if index in [0, 1, 2, 3, 4, 5, 6]:
            if index == 0:
                p = "Username: "
            else:
                if prompt_state == 0:
                    p = "Password: "
                    prompt_state = 1
                elif prompt_state == 1:
                    p = "MFA type: "
                    prompt_state = 2
                elif prompt_state == 2:
                    p = "MFA code: "
                    prompt_state = 3
                else:
                    p = "Response: "

            ans = getpass.getpass(p)
            child.sendline(ans)
        elif index == 7:
            if child.before:
                print(child.before, end='')
            break
        elif index == 8:
            # We timed out waiting for a prompt, but we shouldn't exit if the tunnel is up.
            # Instead of breaking, we just wait longer.
            pass
    except pexpect.EOF:
        if child.before:
            print(child.before, end='')
        break
    except Exception as e:
        print(f"\nWrapper exception: {e}")
        break

print("\nVPN process exited.")
EOF

    python3 /tmp/vpn-wrapper.py
fi

# If openconnect exits (either error or disconnected), clean up the proxy
echo "VPN connection closed or failed. Exiting..."
kill -9 $UVICORN_LAUNCHER_PID 2>/dev/null
pkill -f uvicorn 2>/dev/null
exit 1
