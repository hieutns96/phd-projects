"""
Generate UVa-Padova T1DM Simulator Data for Pre-training

This script generates synthetic glucose data using the UVa-Padova simulator
(simglucose package) for multiple patients over 14 days with realistic meal scenarios.

Based on official simglucose documentation examples.

Requirements:
    - simglucose package must be installed
    - No fallback sample data generation allowed
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import argparse
import os
import json

# Strict dependency check - no fallback allowed
try:
    from simglucose.simulation.env import T1DSimEnv
    from simglucose.simulation.sim_engine import SimObj, sim, batch_sim
    from simglucose.patient.t1dpatient import T1DPatient
    from simglucose.sensor.cgm import CGMSensor
    from simglucose.actuator.pump import InsulinPump
    from simglucose.controller.basal_bolus_ctrller import BBController
    from simglucose.simulation.scenario_gen import RandomScenario
except ImportError as e:
    raise ImportError(
        f"simglucose package is required but not installed: {e}\n"
        "Install it with: pip install simglucose"
    )


def generate_patient_data(patient_name, days=14, seed=0, save_path='./uva_temp'):
    """
    Generate data for a single patient using simglucose UVa-Padova simulator.
    
    Uses RandomScenario for automatic meal generation as recommended by official docs.
    
    Args:
        patient_name: Patient identifier (e.g., 'adult#001', 'adolescent#001', 'child#001')
        days: Number of days to simulate
        seed: Random seed for reproducibility
        save_path: Temporary path for simulation results
        
    Returns:
        DataFrame with columns: time, glucose, CHO, basal, bolus
    """
    # Set start time to beginning of a fixed date for consistency
    start_time = datetime(2023, 1, 1, 0, 0, 0)
    
    # Create patient, sensor, pump objects
    patient = T1DPatient.withName(patient_name)
    sensor = CGMSensor.withName('Dexcom', seed=seed)
    pump = InsulinPump.withName('Insulet')
    
    # Use RandomScenario for automatic realistic meal generation
    # This is the recommended approach per official documentation
    scenario = RandomScenario(start_time=start_time, seed=seed)
    
    # Create environment
    env = T1DSimEnv(patient, sensor, pump, scenario)
    
    # Create basal-bolus controller
    controller = BBController()
    
    # Create simulation object (following official examples)
    sim_obj = SimObj(
        env=env,
        controller=controller,
        sim_time=timedelta(days=days),
        animate=False,
        path=save_path
    )
    
    # Run simulation using sim() function (official API)
    print(f"  Simulating {patient_name} for {days} days...")
    results = sim(sim_obj)
    
    # Process results into our format
    records = []
    if results is not None:
        for idx, row in results.iterrows():
            # Extract data from simulation results
            # Results structure: index=time, columns=['BG', 'CGM', 'CHO', 'insulin', 'LBGI', 'HBGI', 'risk']
            record = {
                'time': idx,
                'cgm_mg_dl': row.get('CGM', np.nan),
                'bg_mg_dl': row.get('BG', np.nan),
                'cho_g': row.get('CHO', 0.0),
                'insulin_u': row.get('insulin', 0.0),
                'basal_u_hr': row.get('basal', 0.0),  # May not be in results
                'bolus_u': row.get('bolus', 0.0),     # May not be in results
                'risk': row.get('risk', 0.0),
            }
            records.append(record)
    
    if len(records) == 0:
        print(f"  ⚠ Warning: No data generated for {patient_name}")
        return pd.DataFrame()
    
    df = pd.DataFrame(records)
    print(f"  ✓ Generated {len(df)} records for {patient_name}")
    return df


def generate_uva_dataset(n_patients=100, days=14, output_dir="uva_generated_data"):
    """
    Generate complete UVa-Padova dataset for transfer learning.
    
    Args:
        n_patients: Number of patients to simulate
        days: Number of days per patient
        output_dir: Directory to save generated data
        
    Returns:
        Combined DataFrame with all patient data
    """
    print("="*60)
    print("UVa-Padova T1DM Simulator Data Generation")
    print("="*60)
    print(f"Patients: {n_patients}")
    print(f"Duration: {days} days per patient")
    print(f"Output: {output_dir}")
    print("="*60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    temp_dir = os.path.join(output_dir, 'temp')
    os.makedirs(temp_dir, exist_ok=True)
    
    all_data = []
    
    # Define patient pools (simglucose has 10 adults, 10 adolescents, 10 children)
    patient_pools = []
    for i in range(1, 11):
        patient_pools.append(f'adult#{i:03d}')
    for i in range(1, 11):
        patient_pools.append(f'adolescent#{i:03d}')
    for i in range(1, 11):
        patient_pools.append(f'child#{i:03d}')
    
    # Select patients to simulate
    if n_patients <= 30:
        selected_patients = patient_pools[:n_patients]
    else:
        # Cycle through patient pool if more than 30 patients requested
        selected_patients = [patient_pools[i % 30] for i in range(n_patients)]
    
    # Generate data for each patient
    for i, patient_name in enumerate(selected_patients):
        print(f"\n[{i+1}/{n_patients}] Processing {patient_name}")
        
        try:
            # Generate patient data
            patient_df = generate_patient_data(
                patient_name=patient_name,
                days=days,
                seed=i,
                save_path=temp_dir
            )
            
            if len(patient_df) > 0:
                # Add patient identifier
                patient_df['patient_id'] = patient_name
                
                # Save individual patient file
                patient_file = os.path.join(output_dir, f"{patient_name}.csv")
                patient_df.to_csv(patient_file, index=False)
                print(f"  ✓ Saved to {patient_name}.csv")
                
                all_data.append(patient_df)
            else:
                print(f"  ✗ No data generated for {patient_name}")
                
        except Exception as e:
            print(f"  ✗ Error generating data for {patient_name}: {e}")
            continue
    
    # Combine all patient data
    if len(all_data) == 0:
        raise ValueError("No data was generated for any patient. Check simglucose installation.")
    
    combined_df = pd.concat(all_data, ignore_index=True)
    
    # Save combined dataset
    combined_file = os.path.join(output_dir, "uva_padova_complete.csv")
    combined_df.to_csv(combined_file, index=False)
    
    # Calculate statistics
    summary = {
        "total_patients": len(all_data),
        "days_per_patient": days,
        "total_records": len(combined_df),
        "date_generated": datetime.now().isoformat(),
        "avg_glucose_mg_dl": float(combined_df['cgm_mg_dl'].mean()),
        "std_glucose_mg_dl": float(combined_df['cgm_mg_dl'].std()),
        "min_glucose_mg_dl": float(combined_df['cgm_mg_dl'].min()),
        "max_glucose_mg_dl": float(combined_df['cgm_mg_dl'].max()),
        "total_meals": int((combined_df['cho_g'] > 0).sum()),
        "avg_meals_per_day": float((combined_df['cho_g'] > 0).sum() / len(all_data) / days),
        "total_insulin_units": float(combined_df['insulin_u'].sum()),
    }
    
    # Save summary
    summary_file = os.path.join(output_dir, "dataset_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Print summary
    print("\n" + "="*60)
    print("DATASET GENERATION COMPLETE")
    print("="*60)
    print(f"Successfully generated: {summary['total_patients']} patients")
    print(f"Duration: {summary['days_per_patient']} days each")
    print(f"Total records: {summary['total_records']:,}")
    print(f"Average glucose: {summary['avg_glucose_mg_dl']:.1f} ± {summary['std_glucose_mg_dl']:.1f} mg/dL")
    print(f"Glucose range: {summary['min_glucose_mg_dl']:.0f} - {summary['max_glucose_mg_dl']:.0f} mg/dL")
    print(f"Total meals: {summary['total_meals']:,}")
    print(f"Avg meals/day: {summary['avg_meals_per_day']:.1f}")
    print(f"Total insulin: {summary['total_insulin_units']:.1f} units")
    print(f"\nFiles saved to: {output_dir}/")
    print("  - uva_padova_complete.csv (combined dataset)")
    print("  - <patient_id>.csv (individual patient files)")
    print("  - dataset_summary.json (statistics)")
    print("="*60)
    
    return combined_df


def main():
    """Command-line interface for data generation"""
    parser = argparse.ArgumentParser(
        description="Generate UVa-Padova T1DM Simulator Dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate 10 patients × 14 days (quick test)
  python generate_uva_data.py --n_patients 10 --days 14
  
  # Generate full dataset: 100 patients × 14 days
  python generate_uva_data.py --n_patients 100 --days 14 --output_dir uva_data
  
  # Generate for shorter pre-training (30 patients × 7 days)
  python generate_uva_data.py --n_patients 30 --days 7
        """
    )
    
    parser.add_argument('--n_patients', type=int, default=10,
                       help='Number of virtual patients to generate (default: 10)')
    parser.add_argument('--days', type=int, default=14,
                       help='Number of days per patient (default: 14)')
    parser.add_argument('--output_dir', type=str, default='uva_generated_data',
                       help='Output directory for generated data (default: uva_generated_data)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.n_patients < 1:
        raise ValueError("n_patients must be at least 1")
    if args.days < 1:
        raise ValueError("days must be at least 1")
    
    # Generate the dataset
    df = generate_uva_dataset(
        n_patients=args.n_patients,
        days=args.days,
        output_dir=args.output_dir
    )
    
    # Show sample
    print("\nSample data (first 10 rows):")
    print(df.head(10).to_string())


if __name__ == "__main__":
    main()
