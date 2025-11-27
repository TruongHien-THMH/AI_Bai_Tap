# datapreperation.py
import wikipediaapi
import os
import time

def fetch_education_data():
    # Cấu hình
    TARGET_SIZE_MB = 8.0  # Mục tiêu dung lượng ~8MB
    OUTPUT_FILE = "education_data.txt"
    LANG = "en"
    
    # User agent bắt buộc theo chính sách mới của Wikipedia
    USER_AGENT = "VNUK_Student_Challenge2_Bot/1.0 (contact@vnuk.edu.vn)"

    # Danh sách các chủ đề hạt giống về Giáo dục
    topics = [
        "Education", "School", "University", "Teaching", "Learning", "Pedagogy",
        "Curriculum", "History of education", "Educational psychology", "Student",
        "Teacher", "Higher education", "Secondary education", "Primary education",
        "Educational technology", "Distance education", "Special education",
        "Vocational education", "Liberal arts education", "Public school",
        "Private school", "Homeschooling", "Standardized test", "Literacy",
        "Scholarship", "Academy", "Tutor", "Lesson", "Classroom"
    ]

    wiki = wikipediaapi.Wikipedia(
        user_agent=USER_AGENT,
        language=LANG,
        extract_format=wikipediaapi.ExtractFormat.WIKI
    )

    if os.path.exists(OUTPUT_FILE):
        print(f"File {OUTPUT_FILE} already exists. Deleting to start fresh...")
        os.remove(OUTPUT_FILE)

    print(f"Starting to download data related to 'Education'...")
    
    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        current_size = 0
        visited = set()
        queue = topics.copy()
        
        while current_size < TARGET_SIZE_MB * 1024 * 1024 and queue:
            topic = queue.pop(0)
            if topic in visited:
                continue
            
            visited.add(topic)
            try:
                page = wiki.page(topic)
                if page.exists():
                    text = page.text
                    # Lọc bỏ các dòng quá ngắn để dữ liệu sạch hơn
                    clean_text = "\n".join([line for line in text.split('\n') if len(line.split()) > 5])
                    
                    if len(clean_text) > 500: # Chỉ lấy bài viết có độ dài nhất định
                        f.write(clean_text + "\n\n<|endoftext|>\n\n")
                        print(f"Added: {topic}")
                        
                        # Lấy thêm các liên kết liên quan để mở rộng danh sách
                        links = list(page.links.keys())
                        # Thêm tối đa 10 link mới vào hàng đợi để tránh lạc đề quá xa
                        for link in links[:10]:
                            if link not in visited and link not in queue:
                                queue.append(link)

                    f.flush()
                    current_size = os.path.getsize(OUTPUT_FILE)
                    print(f"Current Size: {current_size / (1024*1024):.2f} MB")
                
                time.sleep(0.2) # Delay nhỏ để tôn trọng API policy
            except Exception as e:
                print(f"Error fetching {topic}: {e}")

    print(f"\nDone! Data saved to {OUTPUT_FILE} ({current_size / (1024*1024):.2f} MB)")

if __name__ == "__main__":
    fetch_education_data()