#!/usr/bin/env python
"""
CCER Pipeline Hyperparameter Optimizer
--------------------------------------
Run Optuna optimization to find best hyperparameters.

Usage:
    python run_optimizer.py                    # Default: 50 trials, 200 questions
    python run_optimizer.py --trials 100       # More trials
    python run_optimizer.py --sample 300       # Larger sample
    python run_optimizer.py --quick            # Quick test: 10 trials, 50 questions
"""

import argparse
import json
import sys

from ccer_pipeline import PipelineConfig
from ccer_pipeline.optimizer import HyperparameterOptimizer, OptimizationConfig


def main():
    parser = argparse.ArgumentParser(
        description="CCER Hyperparameter Optimizer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--trials", type=int, default=50,
        help="Number of optimization trials (default: 50)"
    )
    parser.add_argument(
        "--sample", type=int, default=200,
        help="Number of questions for evaluation (default: 200)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Quick test mode: 10 trials, 50 questions"
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="Compare mode: run both LLM and no-LLM for each trial"
    )
    parser.add_argument(
        "--table-beta", type=float, default=1.5,
        help="Beta for table Fβ score (default: 1.5, higher = more recall focus)"
    )
    parser.add_argument(
        "--arabic", action="store_true",
        help="Enable Arabic weight optimization (adds arabic_weight to search space)"
    )
    args = parser.parse_args()
    
    # Quick mode override
    if args.quick:
        args.trials = 10
        args.sample = 50
        print("[*] Quick test mode: 10 trials, 50 questions")
    
    compare_text = " + COMPARE LLM vs No-LLM" if args.compare else ""
    arabic_text = " + ARABIC WEIGHT" if args.arabic else ""
    print("=" * 60)
    print(f"[*] CCER Hyperparameter Optimizer (Table-Focused){compare_text}{arabic_text}")
    print("=" * 60)
    print(f"  Trials:        {args.trials}")
    print(f"  Sample size:   {args.sample} questions")
    print(f"  Seed:          {args.seed}")
    print(f"  Objective:     Table F{args.table_beta:.1f} - 0.1*FPR")
    if args.compare:
        print(f"  Compare Mode:  ON (runs both LLM and no-LLM)")
    if args.arabic:
        print(f"  Arabic Weight: OPTIMIZING (range 0.1-0.7)")
    print("=" * 60 + "\n")
    
    # Create configs
    base_config = PipelineConfig()
    opt_config = OptimizationConfig(
        n_trials=args.trials,
        sample_size=args.sample,
        seed=args.seed,
        table_beta=args.table_beta,
        compare_mode=args.compare,
        optimize_arabic=args.arabic,
    )
    
    # Run optimization
    try:
        optimizer = HyperparameterOptimizer(base_config, opt_config)
        best_params = optimizer.optimize()
        
        # Save results
        output_file = "best_params.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump({
                "best_value": optimizer._best_value,
                "best_params": best_params,
                "config": {
                    "trials": args.trials,
                    "sample_size": args.sample,
                    "seed": args.seed,
                }
            }, f, indent=2)
        
        print("\n" + "=" * 60)
        print("✅ OPTIMIZATION COMPLETE")
        print("=" * 60)
        print(f"  Best combined F1: {optimizer._best_value:.4f}")
        print(f"  Results saved to: {output_file}")
        print("\n📋 Best Parameters:")
        for k, v in best_params.items():
            if isinstance(v, float):
                print(f"    {k}: {v:.4f}")
            else:
                print(f"    {k}: {v}")
        print("=" * 60)
        
    except ImportError as e:
        print(f"❌ Error: {e}")
        print("   Install Optuna: pip install optuna")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error: {e}")
        raise


if __name__ == "__main__":
    main()
