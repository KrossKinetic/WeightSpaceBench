# One-port TCP forwarder: lets local-model sandboxes (on an internal network with no internet) reach the
# MLX-Serve port on the host, and nothing else.
FROM alpine:3.20
RUN apk add --no-cache socat
ENTRYPOINT ["socat"]
