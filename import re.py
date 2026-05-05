import re
import urllib.request
import os
import glob

# --- Configuration ---
INPUT_FILE = 'atk.txt' 
OUTPUT_DIR = 'ATK_FrequencyCurves'
MASTER_FILE = 'Master_Microphone_Frequency_Data.csv'

def merge_csvs():
    """Merges all individual CSVs in the output directory into one master file."""
    print("-" * 40)
    print(f"Merging all CSVs into {MASTER_FILE}...")
    
    all_files = glob.glob(os.path.join(OUTPUT_DIR, "*.csv"))
    
    if not all_files:
        print("No files found to merge.")
        return

    with open(MASTER_FILE, 'w', encoding='utf-8') as outfile:
        # Write new header
        outfile.write("brand,model,S3 ID,frequency_hz,db\n")

        for file_path in all_files:
            # Extract brand/model info from the filename (ID_Brand_Model.csv)
            base_name = os.path.basename(file_path).replace(".csv", "")
            parts = base_name.split("_")

            mic_id = parts[0]
            brand = parts[1] if len(parts) > 2 else ""
            model = "_".join(parts[2:]) if len(parts) > 2 else ""

            with open(file_path, 'r', encoding='utf-8') as infile:
                # Skip the header of the individual file
                lines = infile.readlines()
                if len(lines) > 1:
                    for line in lines[1:]:
                        if line.strip():
                            # Pattern in file: mic_id,frequency_hz,db
                            row_data = line.strip().split(',')
                            if len(row_data) == 3:
                                # Write: brand, model, S3 ID, frequency_hz, db
                                outfile.write(f"{brand},{model},{mic_id},{row_data[1]},{row_data[2]}\n")
    
    print(f"Success! Master database created at: {os.path.abspath(MASTER_FILE)}")

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"Reading {INPUT_FILE}...")
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"Error: Could not find {INPUT_FILE}.")
        return
        
    # Clean up and avoid chat UI stripping
    content_clean = re.sub(r'\[\w+:\s*\d+\]', '', content)
    content_clean = content_clean.replace('\n', ' ')
    
    pattern = re.compile(
        r'id="([a-f0-9]{24})"[^>]*>.*?class="brand[^>]*>\s*([^<]+?)\s*</div>.*?class="model[^>]*>\s*([^<]+?)\s*</div>', 
        re.IGNORECASE
    )
    
    mics = []
    for match in pattern.finditer(content_clean):
        mic_id = match.group(1).strip()
        brand = match.group(2).strip()
        model = match.group(3).strip()
        
        # Sanitize for filename safety
        clean_brand = re.sub(r'[\\/*?:"<>|()]', "", brand).replace(" ", "_")
        clean_model = re.sub(r'[\\/*?:"<>|()]', "", model).replace(" ", "_")
        
        filename = f"{mic_id}_{clean_brand}_{clean_model}.csv"
        mics.append({'id': mic_id, 'name': f"{brand} {model}", 'filename': filename})

    print(f"Found {len(mics)} unique microphones. Starting download...")
    print("-" * 40)
    
    success, failed = 0, 0
    
    for mic in mics:
        url = f"https://atk-files-production.s3.amazonaws.com/gear/{mic['id']}/freqcurvescsv"
        out_path = os.path.join(OUTPUT_DIR, mic['filename'])
        
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as response:
                raw_data = response.read().decode('utf-8').strip()
            
            lines = raw_data.splitlines()
            processed_lines = ["mic_id,frequency_hz,db"]
            
            start_idx = 1 if lines[0].lower().startswith("freq") else 0
            
            for line in lines[start_idx:]:
                if line.strip():
                    processed_lines.append(f"{mic['id']},{line.strip()}")
            
            with open(out_path, 'w', encoding='utf-8') as f:
                f.write("\n".join(processed_lines))
            
            print(f"[✓] Saved: {mic['filename']}")
            success += 1
        except Exception as e:
            print(f"[X] Failed: {mic['name']} ({mic['id']}) - {e}")
            failed += 1

    print("-" * 40)
    print(f"Download phase complete. {success} success, {failed} failed.")
    
    if success > 0:
        merge_csvs()

if __name__ == "__main__":
    main()