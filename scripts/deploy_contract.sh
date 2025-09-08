#!/usr/bin/env bash
cd hardhat-project
# Ensure Hardhat node is already running
npx hardhat run --network localhost scripts/deploy.js
# This writes ../deploy_info.json
