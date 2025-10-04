import argparse
import os
import time
import pandas as pd
import logging

# Import our custom modules
import utils
import matching
import visualizations

def main():
    """
    Main execution function to run the entire carpool matching pipeline.
    """
    # 1. Set up command-line argument parsing
    parser = argparse.ArgumentParser(description="AI-Enhanced Carpool Matching Optimizer.")
    parser.add_argument(
        '--input',
        type=str,
        default='data/sample_data.csv',
        help='Path to the input CSV file containing user data.'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='results/',
        help='Directory to save output files (CSV, plots, logs).'
    )
    parser.add_argument(
        '--generate',
        action='store_true',
        help='If specified, generate a new synthetic dataset before running.'
    )
    args = parser.parse_args()

    # 2. Create output directory
    os.makedirs(args.output, exist_ok=True)

    # 3. Set up logging to file
    log_path = os.path.join(args.output, 'errors.log')
    logging.basicConfig(
        filename=log_path,
        level=logging.ERROR,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    start_time = time.time()
    print("--- Starting Carpool Matching Pipeline ---")

    # 4. Optional: Generate synthetic data
    if args.generate:
        utils.generate_synthetic_data(num_users=200, output_path=args.input)

    # 5. Load and preprocess data
    try:
        user_df = utils.load_and_preprocess_data(args.input)
        if user_df is None or user_df.empty:
            raise FileNotFoundError(f"Failed to load or process data from {args.input}. No valid user records found.")
    except Exception as e:
        print(f"\nAn error occurred during data processing. See details in '{log_path}'")
        logging.error("Failed to load or preprocess data.", exc_info=True)
        return

    # 6. Run the matching algorithm
    try:
        results_df, graph = matching.find_matches(user_df)
    except Exception as e:
        print(f"\nAn error occurred during the matching process. See details in '{log_path}'")
        logging.error("Failed during the matching algorithm.", exc_info=True)
        return

    # 7. Save results and print summary
    if results_df.empty:
        print("\nNo matches found based on the given criteria.")
    else:
        # Save the detailed matches to a CSV file
        try:
            results_path = os.path.join(args.output, 'matches.csv')
            results_df.to_csv(results_path, index=False)
            print(f"\nSuccessfully saved {len(results_df)} matches to '{results_path}'")
        except Exception as e:
            print(f"\nAn error occurred while saving results. See details in '{log_path}'")
            logging.error("Failed to save matches.csv.", exc_info=True)
        
        # Calculate and print the console summary
        avg_savings = results_df['cost_savings_pct'].mean()
        total_co2_saved = results_df['co2_saved_kg'].sum()

        print("\n--- Match Summary ---")
        print(f"  => Matches Found: {len(results_df)}")
        print(f"  => Avg. Cost Savings: {avg_savings:.2f}%")
        print(f"  => Total CO2 Saved: {total_co2_saved:.2f} kg")
        print("---------------------\n")

    # 8. Generate visualizations
    try:
        visualizations.generate_all_visualizations(
            results_df=results_df,
            user_df=user_df,
            G=graph,
            output_dir=os.path.join(args.output, 'plots')
        )
    except Exception as e:
        print(f"\nAn error occurred during visualization. See details in '{log_path}'")
        logging.error("Failed to generate visualizations.", exc_info=True)

    # 9. Finalize
    end_time = time.time()
    print(f"--- Pipeline finished in {end_time - start_time:.2f} seconds ---")

if __name__ == '__main__':
    main()