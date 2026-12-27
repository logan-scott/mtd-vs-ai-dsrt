# Controlled vsftpd 2.3.4 backdoor target (CVE-2011-2523): mtd-testbed/vsftpd-backdoor:0.1.0
#
# A single-service, intentionally vulnerable research target for the isolated testbed
# (see vsftpd_backdoor_target.py). Built on the control host from this local, committed
# context (no upstream clone) and loaded onto the targets node from a tarball, like the
# deception responder. Serves FTP on :21; the ":)" backdoor opens a shell on :6200.
# The base image is referenced by tag; pin it by @sha256:<digest> for a reproducible build.
FROM python:3.11-slim

COPY vsftpd_backdoor_target.py /app/vsftpd_backdoor_target.py
WORKDIR /app

EXPOSE 21 6200

ENTRYPOINT ["python", "vsftpd_backdoor_target.py"]
