#!/usr/bin/env python3
"""world_stages.py — 防災ワールドの生成過程を、段ごとのワールドに分けて作る（issue #52）。

同じ範囲（既定: 天田橋の北詰の 128×128 ブロック）を 2 系列で作る。

  s 系 (single)     : データ源を 1 つだけ載せたワールド。地形の段 (s01) 以外は地面を
                      標高 --flat-m の平面にして、そのデータ源が足すものだけを見せる。
                      建物高・樹冠高は平面にする前の実地形との差なので実測のまま。
  c 系 (cumulative) : 実地形に、データ源を 1 つずつ足していくワールド。最後の段が全部入り。

各段は src/make_nbt_hd.py を 1 回ずつ呼ぶ。生成器の既定の動作は変えず、段の差は
コマンドラインの入り切りだけで作る（--flat-terrain-m / --hide-roads / --single-halo /
--anvil-origin は段のために足したオプション）。

出力: <out>/<段>/ (Anvil ワールド), <out>/logs/<段>.log, <out>/manifest.json
      manifest.json に各段のコマンド・所要時間・ログの要点・公開ワールドとの座標の対応を残す。

使い方（Makefile の stages ターゲットから呼ぶ。直接でもよい）:
  python tools/world_stages.py --fgd-dir <FG-GML-503561 dir> [--fgd-dir <503551 dir>] \\
      --lidar 06RC802 --level-template <1.21.11 の level.dat> [--only c01,c02] [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

# 公開ワールド gobo_zenniki_hd（gobo.tizucra.com）のジオリファレンス。
# 出典: tizucra-walk tools/profiles.py の "gobo"（2026-08-20 に実測で確定）。
#   lat = LAT0 - (z + R0) * res_lat,  lon = LON0 + (x + C0) * res_lon
PUBLISHED_GOBO = dict(lat0=33.9152993, lon0=135.1462953, c0=1, r0=1, mid_lat=33.867533)

FLAT = ["--flat-terrain-m", "{flat}"]
FGD_NONE = ["--use-fgd", "--fgd-bld", "", "--fgd-rdedg", ""]
# 基盤地図情報の経路 (--use-fgd) は道路縁を読まなくても空の道路マスクを作るので、既定の
# OSM 道路回廊 (交差点の判定) と OSM の未舗装道 (砂利の小径) が走る。道路を入れない段では
# 止めて、OSM の道が紛れ込まないようにする。
NO_OSM_ROAD = ["--no-road-curb-osm"]

# 段の定義: (id, 系列, 見出し, 使うデータ源, 追加フラグ)
# 追加フラグは共通フラグの後ろに付く（argparse は後勝ち）。{...} は実行時に置換する。
STAGES = [
    # ── s 系: データ源 1 つだけ ──
    ("s01_terrain", "single", "地形", ["点群 grd (地表)"], []),
    ("s02_ortho", "single", "地表の色", ["空中写真 (国土地理院 ort)"],
     FLAT + ["--surface-ortho", "--ortho-layer", "{ortho_layer}"]),
    ("s03_water", "single", "水域", ["基盤地図情報 WA・WStrA"],
     FLAT + FGD_NONE + NO_OSM_ROAD + ["--fgd-wa", "{fgd_wa}"]),
    ("s04_roads", "single", "道路", ["基盤地図情報 RdEdg", "OSM 道路中心線 (交差点の判定)"],
     FLAT + ["--use-fgd", "--fgd-bld", "", "--fgd-rdedg", "{fgd_rdedg}"]),
    ("s05_buildings", "single", "建物", ["基盤地図情報 BldA", "点群 org (DSM−DEM)"],
     FLAT + ["--use-fgd", "--fgd-bld", "{fgd_bld}", "--fgd-rdedg", ""] + NO_OSM_ROAD),
    ("s06_trees", "single", "樹木", ["点群 org (class 3)"],
     FLAT + ["--trees", "--tree-mode", "sparse"]),
    ("s07_bridges", "single", "橋", ["OSM bridge"],
     FLAT + ["--bridges-json", "{bridges}"]),
    # 範囲に線路が無ければ空の平面になる（天田橋の北詰は 0 本）。図と saves では省く。
    ("s08_rail", "single", "鉄道", ["基盤地図情報 RailCL"],
     FLAT + ["--fgd-rail", "{fgd_rail}"]),
    ("s09_poles", "single", "電柱", ["基盤地図情報 RdEdg (道路縁から手続き生成)"],
     FLAT + ["--use-fgd", "--fgd-bld", "", "--fgd-rdedg", "{fgd_rdedg}",
             "--hide-roads", "--power-poles"]),
    ("s10_osm_bld_road", "single", "OSM の建物・道路", ["OSM building・highway"],
     FLAT + ["--use-osm"]),
    ("s11_osm_misc", "single", "OSM の小物", ["OSM 信号・鉄道付帯・柵・バス停・人工物・駐車場・送電線"],
     FLAT + ["--signals", "--railway", "--barriers", "--busstops", "--manmade",
             "--parking-json", "{parking}", "--power-json", "{power}"]),
    # ── c 系: 1 つずつ足す（実地形） ──
    ("c01_terrain", "cumulative", "地形", ["点群 grd"], []),
    ("c02_ortho", "cumulative", "+ 地表の色", ["空中写真"],
     ["--surface-ortho", "--ortho-layer", "{ortho_layer}"]),
    ("c03_water", "cumulative", "+ 水域", ["基盤地図情報 WA・WStrA"],
     ["--surface-ortho", "--ortho-layer", "{ortho_layer}"]
     + FGD_NONE + NO_OSM_ROAD + ["--fgd-wa", "{fgd_wa}"]),
    ("c04_roads", "cumulative", "+ 道路", ["基盤地図情報 RdEdg", "OSM 道路中心線"],
     ["--surface-ortho", "--ortho-layer", "{ortho_layer}",
      "--use-fgd", "--fgd-bld", "", "--fgd-rdedg", "{fgd_rdedg}", "--fgd-wa", "{fgd_wa}"]),
    ("c05_buildings", "cumulative", "+ 建物", ["基盤地図情報 BldA", "点群 org"],
     ["--surface-ortho", "--ortho-layer", "{ortho_layer}",
      "--use-fgd", "--fgd-bld", "{fgd_bld}", "--fgd-rdedg", "{fgd_rdedg}", "--fgd-wa", "{fgd_wa}"]),
    ("c06_trees", "cumulative", "+ 樹木", ["点群 org (class 3)"],
     ["--surface-ortho", "--ortho-layer", "{ortho_layer}",
      "--use-fgd", "--fgd-bld", "{fgd_bld}", "--fgd-rdedg", "{fgd_rdedg}", "--fgd-wa", "{fgd_wa}",
      "--trees", "--tree-mode", "sparse"]),
    ("c07_bridges", "cumulative", "+ 橋", ["OSM bridge"],
     ["--surface-ortho", "--ortho-layer", "{ortho_layer}",
      "--use-fgd", "--fgd-bld", "{fgd_bld}", "--fgd-rdedg", "{fgd_rdedg}", "--fgd-wa", "{fgd_wa}",
      "--trees", "--tree-mode", "sparse", "--bridges-json", "{bridges}"]),
    ("c08_rail_poles", "cumulative", "+ 鉄道・電柱", ["基盤地図情報 RailCL", "RdEdg (電柱)"],
     ["--surface-ortho", "--ortho-layer", "{ortho_layer}",
      "--use-fgd", "--fgd-bld", "{fgd_bld}", "--fgd-rdedg", "{fgd_rdedg}", "--fgd-wa", "{fgd_wa}",
      "--trees", "--tree-mode", "sparse", "--bridges-json", "{bridges}",
      "--fgd-rail", "{fgd_rail}", "--power-poles"]),
    ("c09_full", "cumulative", "+ OSM ほか (全部入り)",
     ["OSM 建物・道路・小物・ランドマーク・水路", "基盤地図情報 WStrL・Cstline"],
     ["--surface-ortho", "--ortho-layer", "{ortho_layer}",
      "--use-fgd", "--fgd-bld", "{fgd_bld}", "--fgd-rdedg", "{fgd_rdedg}", "--fgd-wa", "{fgd_wa}",
      "--trees", "--tree-mode", "sparse", "--bridges-json", "{bridges}",
      "--fgd-rail", "{fgd_rail}", "--power-poles",
      "--use-osm", "--signals", "--railway", "--barriers", "--busstops", "--manmade",
      "--landmarks", "--waterways-fetch",
      "--fgd-wstrl", "{fgd_wstrl}", "--fgd-cstline", "{fgd_cstline}",
      "--parking-json", "{parking}", "--power-json", "{power}", "--tunnels-json", "{tunnels}"]),
]

# ログから拾う要点（段ごとに何がいくつ入ったか）
HIGHLIGHT = re.compile(
    r"^\s*\[(fgd|osm|plateau/osm|fgd-water|waterway|bridge|tunnel|power|rail|parking|signals|"
    r"railway|barrier|busstop|wstr|coastline|manmade|landmark|road-curb|road-unpaved|"
    r"bridge-underroad|flat-terrain|hide-roads|halo|anvil|ortho|trees?|canopy)\]|"
    r"^\s*(obj-height|canopy|DEM patch|Structure size|tiles=)")


def fgd_files(dirs: list[str], layer: str) -> str:
    out = []
    for d in dirs:
        out += sorted(str(p) for p in Path(d).glob(f"*-{layer}-*.xml"))
    return ",".join(out)


def published_origin(dem_info: dict, lat_c: float, lon_c: float, width_m: float,
                     depth_m: float, scale: float, g: dict) -> dict:
    """make_nbt_hd の整列クロップ（_aligned）と同じ式でコアの北西セルを求め、
    公開ワールドのブロック座標へ写す。端数（格子の位相差）も返す。"""
    res_lat = dem_info["res_lat"]; res_lon = dem_info["res_lon"]
    lat_max = dem_info["lat_max"]; lon_min = dem_info["lon_min"]
    lon_per_m = 1.0 / (111320.0 * math.cos(math.radians(lat_c)))
    lat_per_m = 1.0 / 111320.0
    g_row = round((lat_max - lat_c) / res_lat)
    g_col = round((lon_c - lon_min) / res_lon)
    g_hr = int((depth_m / 2) * lat_per_m / res_lat)
    g_hc = int((width_m / 2) * lon_per_m / res_lon)
    R0, C0 = g_row - g_hr, g_col - g_hc
    lat_nw = lat_max - R0 * res_lat
    lon_nw = lon_min + C0 * res_lon
    r = 1.0 / scale
    p_res_lat = r / 111320.0
    p_res_lon = r / (111320.0 * math.cos(math.radians(g["mid_lat"])))
    xf = (lon_nw - g["lon0"]) / p_res_lon - g["c0"]
    zf = (g["lat0"] - lat_nw) / p_res_lat - g["r0"]
    return {"x": int(round(xf)), "z": int(round(zf)),
            "x_frac": round(xf - round(xf), 4), "z_frac": round(zf - round(zf), 4),
            "core_cells": [int(2 * g_hc), int(2 * g_hr)],
            "nw_latlon": [round(lat_nw, 7), round(lon_nw, 7)],
            "dem_crop_rc": [int(R0), int(C0)]}


def fetch_osm(kind: str, bbox: tuple, out: Path) -> dict:
    """Overpass の geom JSON を取得して out に保存（osm_cache の量子化キャッシュ経由）。"""
    from osm_cache import fetch_overpass_geom
    s, w, n, e = bbox
    d = fetch_overpass_geom(kind, s, n, w, e)
    out.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return {"kind": kind, "path": str(out), "n_elements": len(d.get("elements", [])),
            "fetched_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "osm_base": (d.get("osm3s") or {}).get("timestamp_osm_base")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--center", type=float, nargs=2, default=(33.88112, 135.15807),
                    metavar=("LAT", "LON"), help="範囲の中心（既定: 天田橋の北詰）")
    ap.add_argument("--blocks", type=int, default=128, help="一辺のブロック数（既定 128）")
    ap.add_argument("--scale", type=float, default=1.5, help="1 ブロック = 1/scale m（既定 1.5）")
    ap.add_argument("--flat-m", type=float, default=3.0,
                    help="s 系で地面にする平面の標高[m]（既定 3.0）")
    ap.add_argument("--lidar", default="06RC802",
                    help="県の点群の図郭（カンマ区切り）。data_cache/wakayama_lidar/<図郭>_{grd,org}.txt")
    ap.add_argument("--lidar-dir", default=str(REPO / "data_cache" / "wakayama_lidar"))
    ap.add_argument("--fgd-dir", action="append", required=True,
                    help="基盤地図情報の展開先（FG-GML-xxxxxx-ALL-...）。複数可")
    ap.add_argument("--bridges", default=str(REPO / "data_cache" / "osm" / "gobo_bridges_geom.json"))
    ap.add_argument("--ortho-layer", default="ort")
    ap.add_argument("--world-base-y", type=int, default=60,
                    help="公開ワールドと同じ 60（海面 Y=62）")
    ap.add_argument("--level-template", default=None,
                    help="level.dat の雛形（MC 1.21.11 で作られた世界のもの）")
    ap.add_argument("--out", default=str(REPO / "results" / "anvil" / "stages"))
    ap.add_argument("--no-published-origin", action="store_true",
                    help="公開ワールドの座標に合わせず、範囲の北西角を (0, 0) に置く")
    ap.add_argument("--only", default=None, help="作る段の id（カンマ区切り、前方一致）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "osm").mkdir(parents=True, exist_ok=True)
    lat_c, lon_c = args.center
    r = 1.0 / args.scale
    # 一辺 = blocks × r [m]。make_nbt_hd は int(半幅/セル) で切るので浮動小数の誤差で
    # 1 セル欠けないよう 1 cm 足す。
    side_m = args.blocks * r + 0.01

    tiles = [t.strip() for t in args.lidar.split(",") if t.strip()]
    ld = Path(args.lidar_dir)
    grd = ",".join(str(ld / f"{t}_grd.txt") for t in tiles)
    org = ",".join(str(ld / f"{t}_org.txt") for t in tiles)

    wa = ",".join(x for x in (fgd_files(args.fgd_dir, "WA"), fgd_files(args.fgd_dir, "WStrA")) if x)
    subst = {
        "flat": f"{args.flat_m:g}",
        "ortho_layer": args.ortho_layer,
        "fgd_bld": fgd_files(args.fgd_dir, "BldA"),
        "fgd_rdedg": fgd_files(args.fgd_dir, "RdEdg"),
        "fgd_wa": wa,
        "fgd_rail": fgd_files(args.fgd_dir, "RailCL"),
        "fgd_wstrl": fgd_files(args.fgd_dir, "WStrL"),
        "fgd_cstline": fgd_files(args.fgd_dir, "Cstline"),
        "bridges": args.bridges,
    }
    for k in ("fgd_bld", "fgd_rdedg", "fgd_wa", "fgd_rail"):
        if not subst[k]:
            print(f"[stages] 基盤地図情報が見つからない: {k}（--fgd-dir を確認）", file=sys.stderr)
            return 2

    # OSM の面・線（駐車場・送電線・トンネル）は範囲 ±750 m を取得して保存する。
    # 橋は全域の geom JSON（既存）を使う（橋は範囲外の端点までの文脈が要るため）。
    dlat = 750.0 / 111320.0
    dlon = 750.0 / (111320.0 * math.cos(math.radians(lat_c)))
    bbox = (lat_c - dlat, lon_c - dlon, lat_c + dlat, lon_c + dlon)
    osm_meta = []
    for kind, key in (("parking", "parking"), ("power", "power"), ("tunnel", "tunnels")):
        p = out / "osm" / f"{key}_geom.json"
        if args.dry_run:
            subst[key] = str(p)
            continue
        osm_meta.append(fetch_osm(kind, bbox, p))
        subst[key] = str(p)

    origin = None
    if not args.no_published_origin:
        from wakayama_pcd import load_wakayama_dem
        dem_info = load_wakayama_dem(grd, res_m=r, verbose=False)
        origin = published_origin(dem_info, lat_c, lon_c, side_m, side_m, args.scale,
                                  PUBLISHED_GOBO)
        print(f"[stages] 公開ワールドでの北西角 = ({origin['x']}, {origin['z']})  "
              f"端数 x{origin['x_frac']:+.3f} z{origin['z_frac']:+.3f}  "
              f"コア {origin['core_cells'][0]}×{origin['core_cells'][1]} セル")

    common = [
        "--K", "16", "--seed", "0", "--preset", "gobo_walk_1km", "--methods", "gt",
        "--scale", f"{args.scale:g}", "--no-flood", "--fill-gap-osm",
        "--wakayama-grd", grd, "--wakayama-org", org,
        "--center-lat", f"{lat_c}", "--center-lon", f"{lon_c}",
        "--width", f"{side_m}", "--depth", f"{side_m}", "--single-halo",
        "--world-base-y", str(args.world_base_y), "--nbt-compresslevel", "6",
        "--no-litematic", "--no-intermediate-nbt",
        # OSM の geom JSON は段で明示したものだけ使う（既定の全域 JSON を拾わない）
        "--bridges-json", "", "--tunnels-json", "", "--power-json", "", "--parking-json", "",
    ]
    if args.level_template:
        common += ["--anvil-level-template", args.level_template]

    only = [s.strip() for s in args.only.split(",")] if args.only else None
    git_rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
    git_dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "src"],
                                    capture_output=True, text=True).stdout.strip())
    man_path = out / "manifest.json"
    manifest = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    manifest.update({
        "updated": _dt.datetime.now().isoformat(timespec="seconds"),
        "git": {"commit": git_rev, "src_dirty": git_dirty},
        "center_latlon": [lat_c, lon_c], "blocks": args.blocks, "scale": args.scale,
        "side_m": side_m, "flat_m": args.flat_m, "lidar_tiles": tiles,
        "world_base_y": args.world_base_y, "published_origin": origin,
        "published_georef": PUBLISHED_GOBO, "inputs": subst,
    })
    if osm_meta:
        manifest["osm_fetch"] = osm_meta
    stages_done = {s["id"]: s for s in manifest.get("stages", [])}

    for sid, kind, title, sources, extra in STAGES:
        if only and not any(sid.startswith(o) for o in only):
            continue
        world = out / sid
        cmd = [sys.executable, str(REPO / "src" / "make_nbt_hd.py")] + common + [
            "--anvil-world", str(world), "--tag-suffix", f"stage_{sid}"]
        if origin is not None:
            cmd += ["--anvil-origin", str(origin["x"]), str(origin["z"])]
        cmd += [a.format(**subst) for a in extra]
        print(f"\n[stages] === {sid} ({kind}) {title} ===")
        if args.dry_run:
            print("  " + " ".join(repr(c) if (" " in c or c == "") else c for c in cmd[1:]))
            continue
        if world.exists():
            assert world.parent == out, world
            shutil.rmtree(world)           # 整列クロップは merge で書くので前回分を消す
        log = out / "logs" / f"{sid}.log"
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT).returncode
        dt = time.time() - t0
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        hl = [ln.strip() for ln in lines if HIGHLIGHT.search(ln)]
        print(f"  rc={rc}  {dt:.1f}s  log={log}")
        for ln in hl:
            print(f"    {ln[:150]}")
        stages_done[sid] = {"id": sid, "kind": kind, "title": title, "sources": sources,
                            "cmd": cmd[1:], "rc": rc, "elapsed_s": round(dt, 1),
                            "log": str(log), "highlights": hl}
        if rc != 0:
            print("\n".join(lines[-25:]))
            break

    order = [s[0] for s in STAGES]
    manifest["stages"] = sorted(stages_done.values(), key=lambda s: order.index(s["id"]))
    if not args.dry_run:
        man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n[stages] manifest → {man_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
