# Dockerfile for FL-FMD project
# This sets up the complete environment on a Linux server

FROM ubuntu:20.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    wget \
    git \
    python3 \
    python3-pip \
    nodejs \
    npm \
    && rm -rf /var/lib/apt/lists/*

# Install IPFS
RUN wget https://dist.ipfs.tech/go-ipfs/v0.12.0/go-ipfs_v0.12.0_linux-amd64.tar.gz \
    && tar -xvzf go-ipfs_v0.12.0_linux-amd64.tar.gz \
    && cd go-ipfs \
    && bash install.sh \
    && cd .. \
    && rm -rf go-ipfs go-ipfs_v0.12.0_linux-amd64.tar.gz

# Set working directory
WORKDIR /app

# Copy project files
COPY . .

# Install Python dependencies
RUN pip3 install -r requirements.txt

# Install Node.js dependencies for hardhat
RUN cd hardhat-project && npm install

# Initialize IPFS (if needed)
RUN ipfs init || true

# Expose ports (IPFS 5001, Hardhat RPC 8545)
EXPOSE 5001 8545

# Run the full pipeline: deploy contract, run FL, evaluate, report (IPFS assumed running on host)
CMD ["bash", "-c", "cd hardhat-project && npx hardhat node --hostname 0.0.0.0 & sleep 5 && npx hardhat run scripts/deploy.js --network localhost && cd .. && python3 src/data_prep.py && python3 src/fl_server.py && python3 src/evaluate_global.py && python3 src/generate_report.py"]
