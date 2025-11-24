"""
generate_report.py
Generates a final report for the Federated Learning pipeline with IPFS and blockchain metrics.
"""

import json
import os

def generate_report():
    print("📋 Generating Final Report for FL-FMD Pipeline\n")

    # Load FL metrics
    if os.path.exists("fl_metrics.json"):
        with open("fl_metrics.json", "r") as f:
            fl_metrics = json.load(f)
    else:
        print("❌ fl_metrics.json not found. Run the FL server first.")
        return

    # Load gas costs
    if os.path.exists("gas_costs.json"):
        with open("gas_costs.json", "r") as f:
            gas_costs = json.load(f)
    else:
        print("⚠️  gas_costs.json not found. Deploy the contract to get gas costs.")
        gas_costs = {"submitModelHash_gas": "N/A", "getModelHash_gas": "N/A"}

    # Load global evaluation results
    if os.path.exists("global_evaluation.json"):
        with open("global_evaluation.json", "r") as f:
            global_eval = json.load(f)
    else:
        print("⚠️  global_evaluation.json not found. Run evaluate_global.py to get global test results.")
        global_eval = None

    # Load deploy info
    if os.path.exists("deploy_info.json"):
        with open("deploy_info.json", "r") as f:
            deploy_info = json.load(f)
        contract_address = deploy_info.get("address", "N/A")
    else:
        contract_address = "N/A"

    print("=" * 60)
    print("FEDERATED LEARNING WITH IPFS - FINAL REPORT")
    print("=" * 60)

    print(f"\n🔗 Smart Contract Address: {contract_address}")
    print(f"⛽ Gas Cost for submitModelHash: {gas_costs['submitModelHash_gas']} gas units")
    print(f"⛽ Gas Cost for getModelHash: {gas_costs['getModelHash_gas']} gas units")

    # Global Test Evaluation
    if global_eval:
        print("\n🌍 Global Test Set Evaluation:")
        print(f"   Accuracy: {global_eval['accuracy']:.4f}")
        print(f"   F1 Score (Macro): {global_eval['f1']:.4f}")
        print(f"   Precision (Macro): {global_eval['precision']:.4f}")
        print(f"   Recall (Macro): {global_eval['recall']:.4f}")
        # Classification report is optional since it may not be in the JSON
        if 'classification_report' in global_eval:
            print("   Per-Class Performance:")
            for class_name in ['support', 'refute', 'nei']:
                if class_name in global_eval['classification_report']:
                    cls = global_eval['classification_report'][class_name]
                    print(f"     {class_name}: Prec={cls['precision']:.2f}, Rec={cls['recall']:.2f}, F1={cls['f1-score']:.2f}, Support={cls['support']}")

    print("\n📊 Federated Learning Metrics:")

    for round_data in fl_metrics:
        rnd = round_data["round"]
        c1 = round_data["client1"]
        c2 = round_data["client2"]
        print(f"\n--- Round {rnd} ---")
        print(f"Client 1: Acc={c1['accuracy']:.4f}, F1={c1['f1']:.4f}, Prec={c1['precision']:.4f}, Rec={c1['recall']:.4f}")
        print(f"         IPFS Download Time: {c1['ipfs_download_time']:.4f}s")
        print(f"Client 2: Acc={c2['accuracy']:.4f}, F1={c2['f1']:.4f}, Prec={c2['precision']:.4f}, Rec={c2['recall']:.4f}")
        print(f"         IPFS Download Time: {c2['ipfs_download_time']:.4f}s")

    # Summary
    if fl_metrics:
        last_round = fl_metrics[-1]
        avg_acc = (last_round["client1"]["accuracy"] + last_round["client2"]["accuracy"]) / 2
        avg_f1 = (last_round["client1"]["f1"] + last_round["client2"]["f1"]) / 2
        avg_ipfs_time = (last_round["client1"]["ipfs_download_time"] + last_round["client2"]["ipfs_download_time"]) / 2
        print("\n🎯 Summary (Final Round):")
        print(f"  Average Accuracy: {avg_acc:.4f}")
        print(f"  Average F1 Score: {avg_f1:.4f}")
        print(f"  Average IPFS Download Time: {avg_ipfs_time:.4f}s")
    print("\n✅ Report generated successfully!")
    print("💡 Pipeline includes: Decentralized weight sharing via IPFS, Federated Averaging, Multi-class evaluation metrics.")
    print("🔒 Blockchain integration for model hash submission with gas cost tracking.")

if __name__ == "__main__":
    generate_report()
