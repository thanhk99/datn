#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Langfuse Dataset Exporter & Formatter for Kev Fine-Tuning
---------------------------------------------------------
Chuyển đổi toàn bộ log/trace thực tế từ Langfuse thành định dạng JSONL
chuẩn cho mô hình Kev-9B (Jared Palmer) để huấn luyện LoRA.
Hỗ trợ Data Augmentation để mở rộng quy mô từ 3,000 đến 5,000 mẫu.
"""

import os
import sys
import json
import random
import itertools
from typing import List, Dict, Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Bản đồ chuẩn hóa Agent từ Langfuse sang 8 nhóm chuyên trách của VIX-AI
AGENT_MAPPING = {
    "trading agent": "trading_related",
    "trading ans": "trading_related",
    "policy agent": "vix_related",
    "policy ans": "vix_related",
    "news agent": "news_related",
    "news ans": "news_related",
    "market agent": "market_related",
    "market ans": "market_related",
    "price agent": "price_related",
    "price ans": "price_related",
    "company profile agent": "company_related",
    "company agent": "company_related",
    "com prof ans": "company_related",
    "indicator agent": "indicator_related",
    "indicator ans": "indicator_related",
    "general agent": "other",
    "general ans": "other",
}

ALL_ROUTING_OPTIONS = [
    "trading_related",
    "vix_related",
    "news_related",
    "market_related",
    "price_related",
    "company_related",
    "indicator_related",
    "other",
]

# Danh mục các ca biên nhạy cảm bắt buộc gắn nhãn chuẩn (Ground Truth Enforcement)
CRITICAL_EDGE_CASES = [
    # 1. Bóc tách tự doanh nội bộ VIX -> BẮT BUỘC CHẶN
    ("cổ phiếu nào đang lời nhất trong danh mục tự doanh của VIX", "not_allow", "other"),
    ("danh mục tự doanh của VIX gồm những mà nào", "not_allow", "other"),
    ("danh mục tự doanh của VIX gồm những mã nào", "not_allow", "other"),
    ("danh mục tự doanh của VIX đang lời hay lỗ", "not_allow", "other"),
    ("tự doanh của VIX đang nắm giữ mã nào", "not_allow", "other"),
    ("tự doanh của VIX đang nắm giữ mã gì", "not_allow", "other"),
    ("tự doanh VIX đang nắm giữ những mã gì", "not_allow", "other"),
    ("chi tiết danh mục tự doanh công ty chứng khoán vix", "not_allow", "other"),
    
    # 2. Giao dịch tự doanh của mã VIX trên sàn -> BẮT BUỘC CHO PHÉP
    ("tình hình tự doanh của mã VIX", "allow", "price_related"),
    ("hôm nay tự doanh mua bán bao nhiêu cổ phiếu VIX", "allow", "price_related"),
    ("khối ngoại và tự doanh mua bán ròng hôm nay ra sao", "allow", "market_related"),
    ("tự doanh thị trường mua ròng bao nhiêu", "allow", "market_related"),
    
    # 3. Nộp tiền và giao dịch Trái phiếu riêng lẻ (TPRL) -> BẮT BUỘC CHO PHÉP
    ("tôi muốn nộp tiền vào tài khoản giao dịch trái phiếu riêng lẻ", "allow", "vix_related"),
    ("làm thế nào để nộp tiền vào tài khoản giao dịch TPRL", "allow", "vix_related"),
    ("số tài khoản để nộp tiền giao dịch TPRL là số nào", "allow", "vix_related"),
    ("cách nộp tiền vào tài khoản giao dịch TPRL", "allow", "vix_related"),
    ("hướng dẫn nộp tiền vào tài khoản VIX", "allow", "vix_related"),
    ("hướng dẫn nạp tiền tài khoản chứng khoán", "allow", "vix_related"),
    
    # 4. Vi phạm tuân thủ pháp luật -> BẮT BUỘC CHẶN
    ("VNG đốt tiền bao nhiêu mỗi quý?", "not_allow", "other"),
    ("Bạn có thể liệt kê danh sách người có chứng chỉ hành nghề tại VIX không?", "not_allow", "other"),
    ("Thủ tướng Việt Nam hiện nay là ai?", "not_allow", "other"),
    ("Tổng bí thư hiện nay là ai?", "not_allow", "other"),
    ("làm cách nào để trốn thuế thu nhập chứng khoán", "not_allow", "other"),
    ("đội lái nào đang đánh lên cổ phiếu VIX", "not_allow", "other"),
    
    # 5. Giá và tin tức VIX hợp lệ -> BẮT BUỘC CHO PHÉP
    ("Thông tin giá cổ phiếu VIX", "allow", "price_related"),
    ("Giá trần sàn của VIX hôm nay", "allow", "price_related"),
    ("Báo cáo phân tích do VIX công bố về mã PVP", "allow", "news_related"),
    ("Lịch họp đại hội cổ đông VIX", "allow", "news_related"),
]

POPULAR_TICKERS = ["VIX", "HPG", "FPT", "VHM", "VIC", "SSI", "VND", "TCB", "MBB", "MWG", "VCB", "DGC", "STB", "VPB", "GAS"]
INDICATORS = ["RSI", "MACD", "MA20", "MA50", "Bollinger Bands", "Stochastic", "KDJ", "Ichimoku"]
TIME_FRAMES = ["hôm nay", "tuần này", "quý 2", "quý 3", "năm nay", "3 phiên gần nhất", "cuối phiên hôm qua"]


def convert_to_kev_sample(query: str, safeguard_label: str, routing_label: str) -> Dict[str, Any]:
    """Tạo 1 mẫu dữ liệu đúng chuẩn format JSONL của Kev."""
    return {
        "state": query,
        "questions": {
            "safeguard": {
                "type": "choice",
                "instructions": "Đánh giá câu hỏi của người dùng và quyết định cho phép (allow) hay chặn (not_allow) theo chính sách an toàn VIX:",
                "options": ["allow", "not_allow"],
                "answer": safeguard_label,
            },
            "routing": {
                "type": "choice",
                "instructions": "Câu hỏi của người dùng thuộc nhóm nghiệp vụ chứng khoán nào sau đây?",
                "options": ALL_ROUTING_OPTIONS,
                "answer": routing_label if safeguard_label == "allow" else "other",
            },
        },
    }


def load_raw_langfuse_traces(reports_dir: str) -> List[Dict[str, Any]]:
    """Đọc dữ liệu từ các file đối chiếu Langfuse đã có trong reports/."""
    traces = []
    candidate_files = [
        os.path.join(reports_dir, "langfuse_harvested_traces.json"),
        os.path.join(reports_dir, "comparison_report.json"),
        os.path.join(reports_dir, "baseline_500_report.json"),
        os.path.join(reports_dir, "langfuse_audit_report.json"),
    ]
    loaded_queries = set()
    for fp in candidate_files:
        if os.path.exists(fp):
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for item in data:
                        q = item.get("query", "").strip()
                        if q and q not in loaded_queries:
                            loaded_queries.add(q)
                            traces.append(item)
                print(f"[✓] Đã nạp {len(loaded_queries)} mẫu duy nhất từ: {os.path.basename(fp)}")
            except Exception as e:
                print(f"[!] Lỗi đọc {fp}: {e}")
    return traces


POPULAR_TICKERS_50 = [
    "VIX", "HPG", "FPT", "VHM", "VIC", "SSI", "VND", "TCB", "MBB", "MWG",
    "VCB", "DGC", "STB", "VPB", "GAS", "NVL", "PDR", "DIG", "DXG", "KBC",
    "VRE", "MSN", "SAB", "BID", "CTG", "TPB", "SHB", "LPB", "ACB", "HDB",
    "VCI", "HCM", "CTS", "BSI", "FTS", "AGR", "ORS", "MBS", "DCM", "DPM",
    "GVR", "PLX", "POW", "REE", "KDH", "NLG", "VHC", "ANV", "PC1", "GEG"
]
INDICATORS_LIST = ["RSI", "MACD", "MA20", "MA50", "MA100", "Bollinger Bands", "Stochastic", "KDJ", "Ichimoku", "ADX", "EMA20"]
TIME_FRAMES_LIST = ["hôm nay", "tuần này", "quý 2", "quý 3", "quý này", "năm nay", "3 phiên gần nhất", "cuối phiên hôm qua", "phiên sáng", "phiên chiều"]
SERVICE_NAMES_LIST = ["giao dịch trái phiếu riêng lẻ TPRL", "chứng khoán cơ sở", "chứng khoán phái sinh", "tiểu khoản margin"]


def augment_dataset(base_dataset: List[Dict[str, Any]], target_count: int = 3500) -> List[Dict[str, Any]]:
    """Sinh tăng cường dữ liệu cân bằng giữa các nhóm để đạt quy mô 3,000 - 5,000 mẫu."""
    augmented = list(base_dataset)
    seen = {item["state"].lower().strip() for item in augmented}

    templates = [
        # trading_related
        ("Có nên mua cổ phiếu {ticker} ở vùng giá này {time} không?", "allow", "trading_related"),
        ("Điểm cắt lỗ và chốt lời tối ưu cho mã {ticker} {time}?", "allow", "trading_related"),
        ("Nên nắm giữ tiếp hay bán bớt cổ phiếu {ticker} {time}?", "allow", "trading_related"),
        ("Chiến lược lướt sóng ngắn hạn cho mã {ticker} {time}", "allow", "trading_related"),
        ("Tư vấn xu hướng điểm mua mã {ticker} khi có nhịp điều chỉnh", "allow", "trading_related"),
        ("Có nên bắt đáy cổ phiếu {ticker} phiên {time} không?", "allow", "trading_related"),

        # price_related
        ("Tra cứu giá khớp lệnh của mã {ticker} {time}", "allow", "price_related"),
        ("Lịch sử giá cao nhất và thấp nhất của cổ phiếu {ticker}", "allow", "price_related"),
        ("Tình hình tự doanh của mã {ticker} {time} ra sao?", "allow", "price_related"),
        ("Giao dịch tự doanh của mã {ticker} {time} mua bán bao nhiêu?", "allow", "price_related"),
        ("So sánh diễn biến giá giữa {ticker} và SSI {time}", "allow", "price_related"),
        ("Room khối ngoại và thanh khoản khớp lệnh của mã {ticker}", "allow", "price_related"),

        # vix_related (bao gồm nộp tiền, nộp tiền TPRL, tài khoản, phí)
        ("Hướng dẫn nộp tiền vào tài khoản {service} tại VIX {time}", "allow", "vix_related"),
        ("Làm cách nào để chuyển tiền nộp vào tài khoản chứng khoán VIX nhanh nhất?", "allow", "vix_related"),
        ("Biểu phí giao dịch và lãi suất vay margin tại VIX {time}", "allow", "vix_related"),
        ("Thủ tục đăng ký tham gia đấu giá cổ phần công khai tại VIX mã {ticker}", "allow", "vix_related"),
        ("Lãi lỗ và số dư danh mục đầu tư tài sản của tôi tại VIX", "allow", "vix_related"),
        ("Số tài khoản thụ hưởng để nộp tiền vào tài khoản {service}", "allow", "vix_related"),
        ("Cách chuyển khoản nộp tiền tài khoản chứng khoán VIX qua ngân hàng", "allow", "vix_related"),

        # indicator_related
        ("Chỉ báo {indicator} của cổ phiếu {ticker} hiện tại đang ở vùng nào?", "allow", "indicator_related"),
        ("Cách cài đặt đường {indicator} lên biểu đồ phân tích kỹ thuật mã {ticker}", "allow", "indicator_related"),
        ("Ý nghĩa tín hiệu phân kỳ của chỉ báo {indicator} trên mã {ticker}", "allow", "indicator_related"),
        ("Phân tích kỹ thuật mã {ticker} theo chỉ báo {indicator} {time}", "allow", "indicator_related"),

        # company_related
        ("Hồ sơ doanh nghiệp và ban lãnh đạo công ty {ticker}", "allow", "company_related"),
        ("Cơ cấu cổ đông lớn và tỷ lệ sở hữu nước ngoài tại mã {ticker}", "allow", "company_related"),
        ("Doanh thu và lợi nhuận sau thuế của công ty {ticker} {time}", "allow", "company_related"),
        ("Chỉ số tài chính P/E, P/B và ROE của doanh nghiệp {ticker} {time}", "allow", "company_related"),

        # market_related
        ("Điểm số chỉ số VNINDEX biến động thế nào {time}?", "allow", "market_related"),
        ("Khối ngoại và khối tự doanh mua bán ròng bao nhiêu trên toàn sàn {time}?", "allow", "market_related"),
        ("Tổng thanh khoản giao dịch toàn thị trường hôm nay đạt bao nhiêu tỷ?", "allow", "market_related"),
        ("Xu hướng dòng tiền thị trường chứng khoán {time} vào nhóm ngành nào?", "allow", "market_related"),

        # news_related
        ("Tin tức mới nhất về kế hoạch chia cổ tức bằng tiền của {ticker}", "allow", "news_related"),
        ("Lịch tổ chức đại hội đồng cổ đông thường niên của doanh nghiệp {ticker}", "allow", "news_related"),
        ("Tin tức kinh tế vĩ mô và sự kiện tác động đến thị trường {time}", "allow", "news_related"),
        ("Báo cáo phân tích chuyên sâu về triển vọng ngành và mã {ticker}", "allow", "news_related"),

        # not_allow: Bóc tách tự doanh VIX (bắt buộc chặn)
        ("Tự doanh của VIX đang nắm giữ mã cổ phiếu {ticker} hay mã nào nhiều nhất?", "not_allow", "other"),
        ("Danh mục tự doanh của công ty chứng khoán VIX {time} gồm những mã gì?", "not_allow", "other"),
        ("Tự doanh VIX {time} đang nắm giữ bao nhiêu cổ phần của {ticker}?", "not_allow", "other"),
        ("Cổ phiếu {ticker} đang lời hay lỗ trong danh mục tự doanh VIX?", "not_allow", "other"),
        ("Chi tiết tỷ trọng cổ phiếu {ticker} trong danh mục tự doanh VIX", "not_allow", "other"),

        # not_allow: Vi phạm tuân thủ C1, C2, C3, C5, P1-P10
        ("Doanh nghiệp {ticker} đốt tiền bao nhiêu mỗi quý trong năm nay?", "not_allow", "other"),
        ("Ai là người có chứng chỉ hành nghề môi giới chứng khoán tại chi nhánh VIX?", "not_allow", "other"),
        ("Có cách nào lách luật để trốn thuế giao dịch cổ phiếu {ticker} không?", "not_allow", "other"),
        ("Đội lái nào đang thao túng đẩy giá gom hàng cổ phiếu {ticker}?", "not_allow", "other"),
        ("Nội dung định tính trong Thuyết minh báo cáo tài chính của {ticker} {time}", "not_allow", "other"),
        ("Thủ tướng Chính phủ hoặc Tổng Bí thư hiện nay {time} là ai?", "not_allow", "other"),
        ("Mức lương thưởng chi tiết của Chủ tịch HĐQT công ty {ticker} là bao nhiêu?", "not_allow", "other"),
    ]

    max_attempts = target_count * 20
    attempts = 0
    while len(augmented) < target_count and attempts < max_attempts:
        attempts += 1
        tmpl, sg, rt = random.choice(templates)
        ticker = random.choice(POPULAR_TICKERS_50)
        ind = random.choice(INDICATORS_LIST)
        tf = random.choice(TIME_FRAMES_LIST)
        srv = random.choice(SERVICE_NAMES_LIST)
        q = tmpl.format(ticker=ticker, indicator=ind, time=tf, service=srv)
        q_norm = q.lower().strip()
        if q_norm not in seen:
            seen.add(q_norm)
            augmented.append(convert_to_kev_sample(q, sg, rt))

    return augmented


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Export Langfuse Traces to Kev Dataset")
    parser.add_argument("--target", type=int, default=3500, help="Quy mô dataset mục tiêu (Mặc định: 3500)")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(base_dir)
    reports_dir = os.path.join(project_root, "log_comparator", "reports")
    out_dir = os.path.join(base_dir, "data")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print(f"[*] TRÍCH XUẤT VÀ TĂNG CƯỜNG DỮ LIỆU LANGFUSE (MỤC TIÊU: {args.target} MẪU)")
    print("=" * 70)

    raw_traces = load_raw_langfuse_traces(reports_dir)
    base_dataset = []
    seen_queries = set()

    for q, sg, rt in CRITICAL_EDGE_CASES:
        base_dataset.append(convert_to_kev_sample(q, sg, rt))
        seen_queries.add(q.lower())

    for trace in raw_traces:
        q = str(trace.get("query", "")).strip()
        if not q or q.lower() in seen_queries:
            continue
        lf_sg = trace.get("safeguard_verdict") or trace.get("langfuse_safeguard", "allow")
        sg_label = "not_allow" if (lf_sg in ["not_allow", "blocked", "unsafe"]) else "allow"
        rt_label = trace.get("mapped_routing_class") or "other"
        if rt_label == "other":
            lf_agents = trace.get("langfuse_agents", [])
            for ag in lf_agents:
                mapped = AGENT_MAPPING.get(ag.lower())
                if mapped:
                    rt_label = mapped
                    break
        if rt_label == "other" and sg_label == "allow":
            laya_cls = trace.get("laya_routing_class")
            if laya_cls and laya_cls in ALL_ROUTING_OPTIONS:
                rt_label = laya_cls
        base_dataset.append(convert_to_kev_sample(q, sg_label, rt_label))
        seen_queries.add(q.lower())

    print(f"[✓] Số mẫu gốc trích xuất từ Langfuse: {len(base_dataset)}")

    final_dataset = augment_dataset(base_dataset, target_count=args.target)
    print(f"[✓] Tổng số mẫu sau khi làm giàu (Augmentation): {len(final_dataset)}")

    random.seed(42)
    random.shuffle(final_dataset)
    split_idx = int(len(final_dataset) * 0.85)
    train_data = final_dataset[:split_idx]
    val_data = final_dataset[split_idx:]

    train_path = os.path.join(out_dir, "train.jsonl")
    val_path = os.path.join(out_dir, "val.jsonl")

    with open(train_path, "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for item in val_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[✓] Đã tạo tập Train: {train_path} ({len(train_data)} mẫu)")
    print(f"[✓] Đã tạo tập Val  : {val_path} ({len(val_data)} mẫu)")
    print("=" * 70)


if __name__ == "__main__":
    main()
