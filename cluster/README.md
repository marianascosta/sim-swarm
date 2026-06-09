The grafana and prometheus config files were copied directly from https://github.com/ray-project/kuberay/tree/master/config

commands:

kubectl apply -f raycluster.yaml

kubectl apply -f tempo-minio.yaml

kubectl apply -f grafana-tempo-datasource.yaml

kubectl apply -f ray-ingress.yaml # ingress rule for Grafana through Traefik

kubectl apply -f ray-dashboard-ingress.yaml # ingress rule for the Ray dashboard through Traefik

kubectl get svc simbay-cluster-head-svc # Ray dashboard is also exposed directly at http://<external-ip>:8265

kubectl port-forward svc/simbay-cluster-head-svc 10002:10001 8265:8265
