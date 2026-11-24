#!/usr/bin/env bash
#
# Post-installimage setup for Hetzner dedicated server.
# Hardware: Xeon W-2295 18c/36t, 128GB ECC, 2x960GB NVMe (RAID 1) + 16TB HDD
# Primary: Open Testimony + Spoken Testimony
# Secondary: WatchAI voice server
#
# Run as root after installimage + reboot:
#   bash /tmp/setup-hetzner.sh
#
set -euo pipefail

echo "============================================"
echo "  Hetzner dedicated server setup"
echo "============================================"
echo ""

# ---------- 1. System update + base packages ----------

echo "==> [1/8] System update..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get upgrade -y -q
apt-get install -y -q \
  curl wget git unzip jq htop tmux iotop \
  cifs-utils nfs-common \
  ufw fail2ban \
  parted gdisk \
  python3-venv python3-pip

# ---------- 2. Partition and mount 16TB HDD ----------

echo "==> [2/8] Setting up 16TB HDD (/dev/sda -> /srv)..."

if ! lsblk -no FSTYPE /dev/sda1 2>/dev/null | grep -q ext4; then
  echo "   Partitioning /dev/sda..."
  parted -s /dev/sda mklabel gpt
  parted -s /dev/sda mkpart primary ext4 0% 100%
  sleep 1
  mkfs.ext4 -L archive -m 0 /dev/sda1
  echo "   Formatted /dev/sda1 as ext4 (label: archive)"
else
  echo "   /dev/sda1 already formatted, skipping."
fi

mkdir -p /srv
if ! grep -q "LABEL=archive" /etc/fstab; then
  echo "LABEL=archive /srv ext4 defaults,noatime 0 2" >> /etc/fstab
fi
mount -a
echo "   Mounted /srv ($(df -h /srv | tail -1 | awk '{print $2}') total)"

# ---------- 3. Directory structure ----------

echo "==> [3/8] Creating directory structure..."

# NVMe (fast) — models, databases, config
mkdir -p /data/{postgres,models,config}
chmod 700 /data

# HDD (big) — video storage, ZIM, backups
mkdir -p /srv/{minio,zim-workspace,zim-archive,backups,backups/postgres}
chmod 700 /srv/minio /srv/backups

echo "   /data  (NVMe RAID 1) — PostgreSQL, ML models, config"
echo "   /srv   (16TB HDD)    — MinIO video store, ZIM, backups"

# ---------- 4. Docker ----------

echo "==> [4/8] Installing Docker..."
if ! command -v docker &>/dev/null; then
  curl -fsSL https://get.docker.com | sh
fi
systemctl enable --now docker

# Tune Docker for this workload
mkdir -p /etc/docker
cat > /etc/docker/daemon.json <<'JSON'
{
  "log-driver": "json-file",
  "log-opts": {
    "max-size": "50m",
    "max-file": "3"
  },
  "default-shm-size": "2g"
}
JSON
systemctl restart docker

# ---------- 5. Caddy ----------

echo "==> [5/8] Installing Caddy..."
if ! command -v caddy &>/dev/null; then
  apt-get install -y -q debian-keyring debian-archive-keyring apt-transport-https
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' \
    | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' \
    | tee /etc/apt/sources.list.d/caddy-stable.list
  apt-get update -q
  apt-get install -y -q caddy
fi
systemctl enable caddy

# ---------- 6. Firewall ----------

echo "==> [6/8] Configuring firewall..."
ufw default deny incoming
ufw default allow outgoing
ufw allow ssh
ufw allow 80/tcp
ufw allow 443/tcp
ufw --force enable

# ---------- 7. fail2ban ----------

echo "==> [7/8] Configuring fail2ban..."
systemctl enable --now fail2ban

# ---------- 8. Caddy placeholder ----------

echo "==> [8/8] Writing Caddy config placeholder..."

cat > /etc/caddy/Caddyfile <<'CADDY'
# Reverse proxy config — edit domains after deploying apps.
#
# Open Testimony:
#   Uncomment and set your domain after deploying OT docker-compose.
#
# ot.yourdomain.com {
#     reverse_proxy localhost:8000 {
#         flush_interval -1
#         transport http {
#             read_timeout 600s
#         }
#     }
#     request_body {
#         max_size 2GB
#     }
#     # Block external access to unseal endpoint
#     route /unseal/key/* {
#         respond "Forbidden" 403
#     }
# }
#
# Spoken Testimony:
# spoken.yourdomain.com {
#     reverse_proxy localhost:8001 {
#         flush_interval -1
#         transport http {
#             read_timeout 600s
#         }
#     }
#     request_body {
#         max_size 2GB
#     }
# }
#
# WatchAI:
# watchai.yourdomain.com {
#     reverse_proxy /health localhost:8333
#     reverse_proxy /v1/* localhost:8333 {
#         flush_interval -1
#         transport http { read_timeout 120s }
#     }
#     respond "Not found" 404
# }

# Temporary: serve health check on bare IP for verification
:80 {
    respond "ot-hel1 OK" 200
}
CADDY

systemctl reload caddy

# ---------- Summary ----------

IP=$(hostname -I | awk '{print $1}')

echo ""
echo "============================================"
echo "  Setup complete!"
echo ""
echo "  Hardware:"
echo "    CPU:   $(lscpu | grep 'Model name' | sed 's/.*: *//')"
echo "    Cores: $(nproc) threads"
echo "    RAM:   $(free -h | awk '/Mem:/{print $2}')"
echo "    NVMe:  $(df -h /data | tail -1 | awk '{print $2}') usable (RAID 1)"
echo "    HDD:   $(df -h /srv  | tail -1 | awk '{print $2}') usable"
echo ""
echo "  Verify: curl http://$IP  (should say 'ot-hel1 OK')"
echo ""
echo "  Directory layout:"
echo "    /data/postgres       PostgreSQL data (NVMe, fast)"
echo "    /data/models         ML model cache (NVMe, fast)"
echo "    /data/config         App config files"
echo "    /srv/minio           MinIO video storage (HDD, 16TB)"
echo "    /srv/zim-workspace   ZIM build workspace (HDD)"
echo "    /srv/zim-archive     Finished ZIM files (HDD)"
echo "    /srv/backups         Daily backups (HDD)"
echo ""
echo "  Next steps:"
echo ""
echo "  1. Deploy Open Testimony:"
echo "     git clone <ot-repo> /opt/open-testimony"
echo "     cd /opt/open-testimony"
echo "     # Edit .env: set DOMAIN, DB creds, Shamir keys, etc."
echo "     # Point MinIO data at HDD:"
echo "     #   In docker-compose, set minio volume to /srv/minio"
echo "     #   Set postgres volume to /data/postgres"
echo "     #   Set bridge-models volume to /data/models"
echo "     docker compose up -d"
echo ""
echo "  2. Deploy Spoken Testimony:"
echo "     git clone <st-repo> /opt/spoken-testimony"
echo "     cd /opt/spoken-testimony/deploy/vm"
echo "     bash install.sh   # handles Docker Compose setup"
echo "     # Edit .env, then: docker compose --profile minio up -d"
echo ""
echo "  3. Deploy WatchAI (optional):"
echo "     scp -r Server/ root@$IP:/opt/watchai/"
echo "     cd /opt/watchai"
echo "     docker build -t watchai-server -f deploy/Dockerfile.cpu ."
echo "     # Create .env with GOOGLE_API_KEY, ACCESS_KEY, PORT=8333"
echo "     docker compose up -d"
echo ""
echo "  4. Uncomment domains in /etc/caddy/Caddyfile"
echo "     Point DNS A records to $IP"
echo "     systemctl reload caddy  (auto-provisions TLS)"
echo ""
echo "  5. Set up backups:"
echo "     Order a Hetzner Storage Box (€10/mo for 5TB)"
echo "     Mount via CIFS at /mnt/storagebox"
echo "     Set up daily pg_dump + rsync cron"
echo "============================================"
