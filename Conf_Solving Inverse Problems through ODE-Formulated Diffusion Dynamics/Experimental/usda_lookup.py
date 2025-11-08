import requests
import re

# === CONFIG ===
API_KEY = "RlmoRnUm0TqzLcjJxsnaaDYCsW3zAIId5r7kpOJu"  # <-- thay bằng key của bạn
SEARCH_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"

# === UTILITIES ===
def extract_grams(text):
    """Lấy khối lượng (gram) từ chuỗi nhập (vd: '120 g')."""
    m = re.search(r"(\d+)\s*g", text.lower())
    return float(m.group(1)) if m else 100.0


def search_usda_food(query):
    """Gọi API USDA để tìm thực phẩm gần đúng."""
    params = {
        "api_key": API_KEY,
        "query": query,
        "pageSize": 1,
        "dataType": ["Survey (FNDDS)", "Foundation", "Branded"]
    }
    try:
        r = requests.get(SEARCH_URL, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        if "foods" not in data or len(data["foods"]) == 0:
            return None
        return data["foods"][0]
    except Exception as e:
        print("❌ Lỗi khi gọi API:", e)
        return None


def extract_macros(food_json):
    """Trích carbohydrate, fiber, protein (g/100g) từ kết quả JSON."""
    carb = fiber = protein = 0.0
    if "foodNutrients" not in food_json:
        return carb, fiber, protein

    for nut in food_json["foodNutrients"]:
        name = nut.get("nutrientName", "").lower()
        val = nut.get("value", 0.0)
        if "carbohydrate" in name and "total" in name:
            carb = val
        elif "fiber" in name:
            fiber = val
        elif "protein" in name:
            protein = val
    return carb, fiber, protein


def compute_glucose_equivalent(carb_g, fiber_g, protein_g, grams, fP=0.5):
    """
    Tính tổng glucose tương đương (g) từ khẩu phần.
    fP: tỉ lệ protein chuyển thành glucose (mặc định 50%)
    """
    carb_avail = max(carb_g - fiber_g, 0.0)
    carb_digest = carb_avail * grams / 100.0
    protein_digest = protein_g * grams / 100.0
    glucose_equiv = carb_digest + fP * protein_digest
    return carb_digest, protein_digest, glucose_equiv


# === MAIN ===
def main():
    print("=== Tra cứu nhiều món ăn và tổng glucose equivalent qua USDA API ===")
    print("Dán danh sách món (mỗi dòng 1 món, ví dụ):")
    print("Steamed fish cube 106g\nTowel gourd, carrot and shredded pork 124g\nLeaf lettuce 124g\nCoarse grain 137g")
    print("Gõ 'exit' để kết thúc.\n")

    while True:
        print("\nNhập (hoặc dán) danh sách món ăn, kết thúc bằng dòng trống:")
        lines = []
        while True:
            line = input()
            if not line.strip():
                break
            if line.lower().strip() in ("exit", "quit"):
                print("Kết thúc tra cứu.")
                return
            lines.append(line.strip())

        if not lines:
            print("⚠️ Không có món nào được nhập.")
            continue

        total_glucose = 0.0

        print("\n=== KẾT QUẢ TRA CỨU ===")
        for text in lines:
            grams = extract_grams(text)
            print(f"\n🔍 Đang tìm '{text}' ...")
            food = search_usda_food(text)
            if not food:
                print("⚠️  Không tìm thấy món phù hợp.")
                continue

            carb, fiber, protein = extract_macros(food)
            carb_digest, protein_digest, glucose_equiv = compute_glucose_equivalent(carb, fiber, protein, grams)
            total_glucose += glucose_equiv

            food_name = food.get("description", "Unknown")

            print(f"✅ {food_name}")
            print(f"   → Carb: {carb:.2f} g/100g | Fiber: {fiber:.2f} g/100g | Protein: {protein:.2f} g/100g")
            print(f"   → {grams:.0f} g khẩu phần:")
            print(f"        - Carb tiêu hóa: {carb_digest:.2f} g")
            print(f"        - Protein: {protein_digest:.2f} g")
            print(f"        - Glucose tương đương: {glucose_equiv:.2f} g (bao gồm 50% protein)")

        print("\n------------------------------------")
        print(f"🍚 Tổng glucose tương đương toàn bữa: ≈ {total_glucose:.2f} g")
        print("------------------------------------\n")


if __name__ == "__main__":
    main()
