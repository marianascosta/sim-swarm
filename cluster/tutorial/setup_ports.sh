#!/usr/bin/env bash
set -euo pipefail

CLUSTER="pysimbay-raycluster"
HEAD_SVC="${CLUSTER}-head-svc"

echo ""
echo "Ray Cluster Port Forward Guide"
echo "================================"
echo ""

if ! kubectl get svc "$HEAD_SVC" >/dev/null 2>&1; then
  echo "Cluster not found or head service missing:"
  echo "  $HEAD_SVC"
  exit 1
fi

echo "Cluster detected: $CLUSTER"
echo ""

echo "A) REQUIRED FOR JOB SUBMISSION"
echo "------------------------------"
echo "1. Ray Dashboard + Jobs API"
echo "   kubectl port-forward svc/$HEAD_SVC 8265:8265"
echo "   -> http://127.0.0.1:8265"
echo ""

echo "2. Ray Client / Job gRPC Port (REQUIRED)"
echo "   kubectl port-forward svc/$HEAD_SVC 10001:10001"
echo "   NOTE: this is required for ray job submission stability"
echo ""

echo "B) OPTIONAL (debug / observability)"
echo "----------------------------------"
echo "3. Service overview"
echo "   kubectl get svc | grep $CLUSTER"
echo ""

echo "4. Pods"
echo "   kubectl get pods -l ray.io/cluster=$CLUSTER"
echo ""

echo "5. Logs (head node)"
echo "   kubectl logs -l ray.io/node-type=head"
echo ""

echo "C) QUICK START (recommended)"
echo "----------------------------"
echo "Terminal 1:"
echo "  kubectl port-forward svc/$HEAD_SVC 8265:8265 10001:10001"
echo ""
echo "Then run:"
echo "  uv run ray job submit --address http://127.0.0.1:8265 -- <script>"
echo ""

echo "Done"