// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

contract FLContract {
    // mapping from client address to latest IPFS hash (CID)
    mapping(address => string) public clientModelHashes;

    // submit a model hash (CID) for the msg.sender
    function submitModelHash(string memory _ipfsHash) public {
        clientModelHashes[msg.sender] = _ipfsHash;
    }

    // read back the hash for a given client address
    function getModelHash(address _client) public view returns (string memory) {
        return clientModelHashes[_client];
    }
}
