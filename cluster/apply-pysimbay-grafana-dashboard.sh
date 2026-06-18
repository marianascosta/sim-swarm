#!/usr/bin/env bash
set -euo pipefail

LABEL="grafana_dashboard=1"

NAMESPACE="prometheus-system"

DASHBOARD_FILE="pysimbay/cluster/kuberay/config/grafana/simbay_grafana_dashboard.json"
CONFIGMAP_NAME="pysimbay-grafana-dashboard"
CONFIGMAP_KEY="pysimbay_grafana_dashboard.json"

kubectl create configmap "${CONFIGMAP_NAME}" \
  --namespace "${NAMESPACE}" \
  --from-file="${CONFIGMAP_KEY}=${DASHBOARD_FILE}" \
  --dry-run=client \
  --output=yaml \
  | kubectl label --local --filename=- "${LABEL}" --output=yaml \
  | kubectl apply --filename=-
