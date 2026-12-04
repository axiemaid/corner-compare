#!/usr/bin/env python3
"""
Corner Compare Pipeline — onchain card corner image comparison.

Given a CORNER txid:
1. Fetch image from chain (via WhatsonChain or local cache)
2. Extract black channel (LAB inversion)
3. Screen angle via FFT (halftone printing fingerprint)
4. Morphology per region (art border, code, artwork, card edge)
5. Compare against all indexed corner images

No alignment step — CORNER images are already aligned by corner-suite
before upload. They arrive as 900×900 canonical frames.

Usage:
    # Process a single txid (fetch + fingerprint)
    python3 pipeline.py <txid>

    # Process all txids from corner-ledger.json
    python3 pipeline.py --index-all

    # Compare a txid against all indexed
    python3 pipeline.py <txid> --compare

    # Reprocess all indexed (refresh fingerprints)
    python3 pipeline.py --reprocess
"""

import sys, os, json, argparse, subprocess, time
import numpy as np
import cv2

from screen import extract_screen_angle, angular_distance
from morph import extract_morphology, compare_morphology, extract_black

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, 'data')
INDEXED_DIR = os.path.join(DATA_DIR, 'indexed')
RESULTS_DIR = os.path.join(DATA_DIR, 'results')
WoC_API = 'https://api.whatsonchain.com/v1/bsv/main'
LEDGER_PATH = os.path.join(os.environ.get('HOME', '/root'), '.openclaw', 'corner-suite', 'corner-ledger.json')

os.makedirs(INDEXED_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def fetch_corner_image(txid):
    """Fetch CORNER image from WhatsonChain."""
    url = f'{WoC_API}/tx/{txid}/hex'
    for attempt in range(8):
        result = subprocess.run(['curl', '-s', '--max-time', '30', url],
                              capture_output=True, text=True)
        raw = result.stdout.strip().strip('"').strip()
        if raw and len(raw) > 100 and all(c in '0123456789abcdef' for c in raw.lower()):
            tx_hex = raw
            break
        print(f'  WoC error (attempt {attempt+1}), retrying in {3*(attempt+1)}s...')
        time.sleep(3 * (attempt + 1))
    else:
        raise Exception('Image not available from WoC')

    tx_buf = bytes.fromhex(tx_hex)

    # Parse TX outputs to find CORNER OP_RETURN
    offset = 4
    vin_count = tx_buf[offset]; offset += 1
    if vin_count >= 0xfd:
        if vin_count == 0xfd: vin_count = int.from_bytes(tx_buf[offset:offset+2], 'little'); offset += 2
        elif vin_count == 0xfe: vin_count = int.from_bytes(tx_buf[offset:offset+4], 'little'); offset += 4

    for _ in range(vin_count):
        offset += 36
        script_len = tx_buf[offset]; offset += 1
        if script_len >= 0xfd:
            if script_len == 0xfd: script_len = int.from_bytes(tx_buf[offset:offset+2], 'little'); offset += 2
            elif script_len == 0xfe: script_len = int.from_bytes(tx_buf[offset:offset+4], 'little'); offset += 4
        offset += script_len + 4

    vout_count = tx_buf[offset]; offset += 1
    if vout_count >= 0xfd:
        if vout_count == 0xfd: vout_count = int.from_bytes(tx_buf[offset:offset+2], 'little'); offset += 2
        elif vout_count == 0xfe: vout_count = int.from_bytes(tx_buf[offset:offset+4], 'little'); offset += 4

    for _ in range(vout_count):
        offset += 8
        script_len = tx_buf[offset]; offset += 1
        if script_len >= 0xfd:
            if script_len == 0xfd: script_len = int.from_bytes(tx_buf[offset:offset+2], 'little'); offset += 2
            elif script_len == 0xfe: script_len = int.from_bytes(tx_buf[offset:offset+4], 'little'); offset += 4
        script = tx_buf[offset:offset+script_len]
        offset += script_len

        if len(script) > 2 and script[0] == 0x00 and script[1] == 0x6a:
            s = 2
            pushes = []
            while s < len(script):
                op = script[s]
                if op <= 0x4b:
                    pushes.append(script[s+1:s+1+op]); s += 1 + op
                elif op == 0x4c:
                    ln = script[s+1]; pushes.append(script[s+2:s+2+ln]); s += 2 + ln
                elif op == 0x4d:
                    ln = int.from_bytes(script[s+1:s+3], 'little'); pushes.append(script[s+3:s+3+ln]); s += 3 + ln
                elif op == 0x4e:
                    ln = int.from_bytes(script[s+1:s+5], 'little'); pushes.append(script[s+5:s+5+ln]); s += 5 + ln
                else:
                    break

            if len(pushes) >= 2 and pushes[0] == b'CORNER':
                return pushes[1]

    return None


def process_image(img_bgr, name):
    """Full pipeline: image → black → screen angle → morphology.

    No alignment needed — CORNER images are pre-aligned 900×900.

    Returns result dict and saves intermediate images.
    """
    result = {'name': name, 'success': False, 'steps': {}}

    # Step 1: Verify dimensions
    h, w = img_bgr.shape[:2]
    result['steps']['0_image'] = {
        'width': w,
        'height': h,
        'channels': img_bgr.shape[2] if img_bgr.ndim == 3 else 1,
    }

    if h != 900 or w != 900:
        # Resize to canonical if slightly off
        if abs(h - 900) < 50 and abs(w - 900) < 50:
            img_bgr = cv2.resize(img_bgr, (900, 900), interpolation=cv2.INTER_AREA)
            result['steps']['0_image']['resized'] = True
        else:
            result['error'] = f'unexpected dimensions: {w}x{h} (expected 900x900)'
            return result

    # Step 2: Black channel
    black = extract_black(img_bgr)
    cv2.imwrite(os.path.join(INDEXED_DIR, f'{name}-black.png'), black)
    result['steps']['1_black'] = {
        'mean': round(float(black.mean()), 1),
        'std': round(float(black.std()), 1),
    }

    # Step 3: Screen angle
    sa, fft_viz = extract_screen_angle(black, viz=True)
    cv2.imwrite(os.path.join(INDEXED_DIR, f'{name}-fft.png'), fft_viz)
    result['steps']['2_angle'] = sa
    result['screen_angle'] = sa['angle']
    result['period'] = sa['period']
    result['snr'] = sa['snr']

    # Step 4: Morphology (per region)
    morph = extract_morphology(img_bgr, black_channel=black)
    if morph is not None:
        # Save art border crop for NCC comparison
        for region_name in ['art_border', 'code', 'artwork']:
            crop = morph['crops'].get(region_name)
            if crop is not None:
                cv2.imwrite(os.path.join(INDEXED_DIR, f'{name}-{region_name}.png'),
                           crop.astype(np.uint8))

        result['steps']['3_morph'] = {}
        for region_name, r in morph['regions'].items():
            if r is not None:
                result['steps']['3_morph'][region_name] = {
                    'hu_moments': [round(h, 3) for h in r['hu_moments']],
                    'aspect': round(r['aspect'], 3),
                    'density': round(r['density'], 3),
                    'stroke_width': round(r['stroke_width'], 1),
                    'ink_mean': round(r['ink_mean'], 1),
                    'ink_cv': round(r['ink_cv'], 3),
                }
        result['morph'] = result['steps']['3_morph']
    else:
        result['steps']['3_morph'] = None

    result['success'] = True
    return result


def compare_txid(txid, results):
    """Compare a txid's fingerprint against all indexed results.

    Returns list of matches sorted by NCC (descending).
    Compares art_border region primarily (most stable feature).
    """
    query = results.get(txid)
    if not query or not query.get('success'):
        return []

    query_crop_path = os.path.join(INDEXED_DIR, f'{txid}-art_border.png')
    query_crop = None
    if os.path.exists(query_crop_path):
        query_crop = cv2.imread(query_crop_path, cv2.IMREAD_GRAYSCALE)
        if query_crop is not None:
            query_crop = query_crop.astype(np.float64)

    matches = []
    for other_txid, other in results.items():
        if other_txid == txid:
            continue
        if not other.get('success'):
            continue

        entry = {'txid': other_txid, 'name': other.get('name', other_txid)}

        # Screen angle distance
        qa = query.get('screen_angle')
        oa = other.get('screen_angle')
        if qa is not None and oa is not None:
            entry['angle_query'] = round(qa, 1)
            entry['angle_match'] = round(oa, 1)
            entry['angle_distance'] = round(angular_distance(qa, oa), 1)
        else:
            entry['angle_distance'] = None

        # Morphology comparison (art_border region)
        qm = query.get('morph', {}).get('art_border')
        om = other.get('morph', {}).get('art_border')
        if qm and om:
            hu_q = np.array(qm.get('hu_moments', []))
            hu_o = np.array(om.get('hu_moments', []))
            if len(hu_q) == len(hu_o) and len(hu_q) > 0:
                entry['hu_distance'] = round(float(np.sqrt(np.sum((hu_q - hu_o)**2))), 3)
            entry['stroke_diff'] = round(abs(qm.get('stroke_width', 0) - om.get('stroke_width', 0)), 1)
            entry['density_diff'] = round(abs(qm.get('density', 0) - om.get('density', 0)), 3)
        else:
            entry['hu_distance'] = None
            entry['stroke_diff'] = None
            entry['density_diff'] = None

        # NCC on art_border crops
        other_crop_path = os.path.join(INDEXED_DIR, f'{other_txid}-art_border.png')
        if query_crop is not None and os.path.exists(other_crop_path):
            other_crop = cv2.imread(other_crop_path, cv2.IMREAD_GRAYSCALE)
            if other_crop is not None:
                other_crop = other_crop.astype(np.float64)
                from morph import best_ncc
                ncc, best_angle = best_ncc(query_crop, other_crop, angle_range=2.0, angle_step=0.1)
                entry['ncc'] = round(ncc, 3)
                entry['ncc_angle'] = round(best_angle, 2)
            else:
                entry['ncc'] = None
                entry['ncc_angle'] = None
        else:
            entry['ncc'] = None
            entry['ncc_angle'] = None

        matches.append(entry)

    matches.sort(key=lambda x: -(x['ncc'] if x['ncc'] is not None else -1))
    return matches


def load_all_results():
    """Load all cached results from data/results/."""
    results = {}
    if not os.path.exists(RESULTS_DIR):
        return results
    for f in os.listdir(RESULTS_DIR):
        if f.endswith('.json') and not f.startswith('comparison'):
            txid = f[:-5]
            try:
                results[txid] = json.load(open(os.path.join(RESULTS_DIR, f)))
            except:
                pass
    return results


def save_result(txid, result):
    with open(os.path.join(RESULTS_DIR, f'{txid}.json'), 'w') as f:
        json.dump(result, f, indent=2, default=str)


def load_ledger():
    if os.path.exists(LEDGER_PATH):
        with open(LEDGER_PATH) as f:
            return json.load(f)
    return []


def main():
    parser = argparse.ArgumentParser(description='Corner Compare Pipeline')
    parser.add_argument('txid', nargs='?', help='CORNER txid to process')
    parser.add_argument('--compare', action='store_true', help='Compare txid against all indexed')
    parser.add_argument('--index-all', action='store_true', help='Process all txids from ledger')
    parser.add_argument('--reprocess', action='store_true', help='Reprocess all indexed from cached images')
    args = parser.parse_args()

    if args.index_all:
        ledger = load_ledger()
        if not ledger:
            print(f'No ledger found at {LEDGER_PATH}')
            sys.exit(1)

        print(f'Indexing {len(ledger)} CORNER txid(s)...\n')
        for i, entry in enumerate(ledger):
            txid = entry['txid']
            result_path = os.path.join(RESULTS_DIR, f'{txid}.json')
            if os.path.exists(result_path):
                print(f'[{i+1}/{len(ledger)}] {txid[:12]}... already indexed, skipping')
                continue

            print(f'[{i+1}/{len(ledger)}] {txid[:12]}... fetching from chain')
            try:
                img_buf = fetch_corner_image(txid)
            except Exception as e:
                print(f'  ✗ {e}')
                print()
                continue
            if img_buf is None:
                print(f'  ✗ No CORNER image found in tx')
                print()
                continue

            arr = np.frombuffer(img_buf, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                print(f'  ✗ Cannot decode image')
                continue

            print(f'  Image: {img.shape[1]}x{img.shape[0]}, {len(img_buf)//1024}KB')

            result = process_image(img, txid)
            result['txid'] = txid
            result['file'] = entry.get('file', '')
            result['size'] = entry.get('size', len(img_buf))
            save_result(txid, result)

            if result['success']:
                print(f'  ✓ angle={result["screen_angle"]:.1f}° period={result["period"]:.1f}px snr={result["snr"]:.1f}')
            else:
                print(f'  ✗ {result.get("error", "failed")}')

            if i < len(ledger) - 1:
                time.sleep(3)
            print()

        # Summary
        results = load_all_results()
        if len(results) >= 2:
            print('\n=== Pairwise Comparison ===')
            for txid in sorted(results.keys()):
                r = results[txid]
                if r.get('success'):
                    print(f'  {txid[:12]}... angle={r["screen_angle"]:.1f}° snr={r["snr"]:.1f}')

            first = sorted(results.keys())[0]
            matches = compare_txid(first, results)
            if matches:
                print(f'\n=== {first[:12]}... vs all ===')
                for m in matches[:5]:
                    ncc_str = f'ncc={m["ncc"]:.3f}' if m.get('ncc') is not None else 'ncc=N/A'
                    ang_str = f'{m["angle_distance"]:.1f}°' if m.get('angle_distance') is not None else 'angle=N/A'
                    print(f'  {m["txid"][:12]}... {ncc_str} {ang_str}')

        return

    if args.txid:
        txid = args.txid

        if args.compare:
            results = load_all_results()
            if txid not in results:
                print(f'TXID {txid} not indexed. Run: python3 pipeline.py {txid} first')
                sys.exit(1)

            matches = compare_txid(txid, results)
            if not matches:
                print('No matches found')
                sys.exit(0)

            print(f'=== Comparison for {txid} ===\n')
            for m in matches[:10]:
                ncc_str = f'ncc={m["ncc"]:.3f}' if m.get('ncc') is not None else 'ncc=N/A'
                ang_str = f'{m["angle_distance"]:.1f}°' if m.get('angle_distance') is not None else 'angle=N/A'
                hu_str = f'hu={m["hu_distance"]:.3f}' if m.get('hu_distance') is not None else 'hu=N/A'
                print(f'  {m["txid"][:16]}... {ncc_str}  {ang_str}  {hu_str}')
            return

        # Process single txid
        result_path = os.path.join(RESULTS_DIR, f'{txid}.json')
        if os.path.exists(result_path):
            print(f'Already indexed. Use --compare to compare.')
            sys.exit(0)

        print(f'Fetching {txid} from chain...')
        img_buf = fetch_corner_image(txid)
        if img_buf is None:
            print('✗ No CORNER image found in tx')
            sys.exit(1)

        arr = np.frombuffer(img_buf, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            print('✗ Cannot decode image')
            sys.exit(1)

        print(f'Image: {img.shape[1]}x{img.shape[0]}, {len(img_buf)//1024}KB')

        result = process_image(img, txid)
        result['txid'] = txid
        save_result(txid, result)

        if result['success']:
            print(f'✓ angle={result["screen_angle"]:.1f}° period={result["period"]:.1f}px snr={result["snr"]:.1f}')
            print(f'  Regions:')
            for region_name, r in result.get('morph', {}).items():
                if r:
                    print(f'    {region_name}: density={r["density"]:.3f} stroke={r["stroke_width"]:.1f}px ink={r["ink_mean"]:.1f}')

            results = load_all_results()
            if len(results) >= 2:
                matches = compare_txid(txid, results)
                if matches:
                    print(f'\nTop 5 matches:')
                    for m in matches[:5]:
                        ncc_str = f'ncc={m["ncc"]:.3f}' if m.get('ncc') is not None else 'ncc=N/A'
                        ang_str = f'{m["angle_distance"]:.1f}°' if m.get('angle_distance') is not None else 'angle=N/A'
                        print(f'  {m["txid"][:16]}... {ncc_str}  {ang_str}')
        else:
            print(f'✗ {result.get("error", "failed")}')

        return

    parser.print_help()


if __name__ == '__main__':
    main()
