#!/usr/bin/env bash

# Trap termination signals to cleanly tear down background forwarders on Ctrl+C
trap 'echo "Terminating port-forwards..."; kill $(jobs -p) 2>/dev/null; exit' SIGINT SIGTERM

echo "Initializing cluster port-forwards..."

# 1. Simbay Cluster Head Services
kubectl port-forward svc/simbay-cluster-head-svc 10001:10001 8265:8265 8080:8080 > /dev/null 2>&1 &

# 2. Grafana Dashboard
kubectl port-forward deployment/prometheus-grafana -n prometheus-system 3000:3000 > /dev/null 2>&1 &

# 3. Prometheus Server (Local Metrics Endpoint)
kubectl port-forward svc/prometheus-kube-prometheus-prometheus -n prometheus-system 9090:9090 > /dev/null 2>&1 &

kubectl port-forward -n observability svc/tempo 4318:4318> /dev/null 2>&1 &

echo "All tunnels established in the background:"
echo "  - Simbay Cluster: 10001, 8265, 8080"
echo "  - Grafana:        3000"
echo "  - Prometheus:     9090"
echo "  - Tempo:          4318"
echo "Press [CTRL+C] to stop all forwarding sessions."

# Keep the foreground shell alive and wait on background jobs
wait