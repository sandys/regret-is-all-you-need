from datasets import load_dataset
import argparse

def inspect(split="dev"):
    print(f"Loading SWE-bench Multimodal ({split})...")
    ds = load_dataset("SWE-bench/SWE-bench_Multimodal", split=split)
    
    print(f"Total tasks: {len(ds)}")
    
    # Group by repo
    repos = {}
    for item in ds:
        repo = item['repo']
        repos[repo] = repos.get(repo, 0) + 1
        
    print("\nRepository Distribution:")
    for repo, count in sorted(repos.items(), key=lambda x: x[1], reverse=True):
        print(f"  {repo}: {count}")

    # Show first visual task
    print("\n--- Example Visual Task ---")
    example = ds[0]
    print(f"Instance ID: {example['instance_id']}")
    print(f"Repo: {example['repo']}")
    print(f"Problem: {example['problem_statement'][:200]}...")
    
if __name__ == "__main__":
    inspect()
