BASE_IMAGE ?= rayproject/ray:2.55.1-py312-cu129
IMAGE_REPO ?= marianascosta/simbay-ray
IMAGE_TAG ?= demo.2.55.1
IMAGE ?= $(IMAGE_REPO):$(IMAGE_TAG)
RAY_CLUSTER_FILE ?= pysimbay/cluster/raycluster.yaml

.PHONY: help install-dev docker-build-image docker-push-image docker-release-image cluster-apply cluster-delete cluster-recreate cluster-status ray-connection ray-health-check

help:
	echo "install-dev           Install dependencies with dev tools"
	echo "docker-release-image  Build and push $(IMAGE)"
	echo "cluster-recreate      Delete + apply RayCluster"
	echo "cluster-status        Show Kubernetes pods"
	echo "ray-connection        Port-forward Ray services"
	echo "ray-health-check      Check Ray dashboard health"

install-dev:
	poetry install --with dev

docker-build-image:
	docker build --build-arg BASE_IMAGE=$(BASE_IMAGE) -t $(IMAGE) .

docker-push-image:
	docker push $(IMAGE)

docker-release-image: docker-build-image docker-push-image

cluster-apply: docker-build-image
	kubectl apply -f $(RAY_CLUSTER_FILE)

cluster-delete:
	kubectl delete -f $(RAY_CLUSTER_FILE) --ignore-not-found=true

cluster-recreate: cluster-delete cluster-apply

cluster-status:
	kubectl get pods -o wide

ray-connection:
	kubectl port-forward svc/simbay-cluster-head-svc \
	10002:10001 \
	8265:8265 \
	6379:6379 > /dev/null 2>&1 & \
	echo "Ray connected:" && \
	echo "  Client: ray://localhost:10002" && \
	echo "  Dashboard: http://localhost:8265"

ray-health-check:
	curl -sf http://localhost:8265/api/version >/dev/null && echo "Ray OK" || echo "Ray NOT reachable"
