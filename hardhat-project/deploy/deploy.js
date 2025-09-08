const fs = require("fs");
const hre = require("hardhat");

async function main() {
  const FLContract = await hre.ethers.getContractFactory("FLContract");
  const fl = await FLContract.deploy();
  await fl.waitForDeployment();
  console.log("FLContract deployed to:", await fl.getAddress());

  // read artifact to get ABI
  const artifact = await hre.artifacts.readArtifact("FLContract");

  const out = {
    address: await fl.getAddress(),
    abi: artifact.abi
  };

  // write to repo root so Python can read it
  fs.writeFileSync("../deploy_info.json", JSON.stringify(out, null, 2));
  console.log("Wrote deploy_info.json to repo root.");

  // Measure gas for submitting model hashes
  const [deployer, client1, client2] = await hre.ethers.getSigners();
  console.log("\n--- Gas Cost Measurements ---");

  // Submit hash for client1
  const tx1 = await fl.connect(client1).submitModelHash("QmExampleHash1");
  const receipt1 = await tx1.wait();
  console.log(`Gas used for submitModelHash (client1): ${receipt1.gasUsed.toString()}`);

  // Submit hash for client2
  const tx2 = await fl.connect(client2).submitModelHash("QmExampleHash2");
  const receipt2 = await tx2.wait();
  console.log(`Gas used for submitModelHash (client2): ${receipt2.gasUsed.toString()}`);

  // Get hash (view function, gas 0)
  const hash1 = await fl.getModelHash(client1.address);
  console.log(`Retrieved hash for client1: ${hash1}`);

  // Save gas costs to file
  const gasCosts = {
    submitModelHash_gas: receipt1.gasUsed.toString(),
    getModelHash_gas: "0"  // view function
  };
  fs.writeFileSync("../gas_costs.json", JSON.stringify(gasCosts, null, 2));
  console.log("Wrote gas_costs.json to repo root.");
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
