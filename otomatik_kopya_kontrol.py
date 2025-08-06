import os
import hashlib
import shutil
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import time

# Yollar
SOURCE_FOLDER = r"C:\Users\MSI\Desktop\Kemik resimleri\yeni_gelenler"
TARGET_FOLDER = r"C:\Users\MSI\Desktop\Kemik resimleri\veri_kumesi"
SUPPORTED_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.webp')


def calculate_file_hash(file_path):
    """Dosyanın MD5 hash değerini hesaplar"""
    with open(file_path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def is_duplicate_file(new_file):
    """Hedef klasörde aynı dosyanın olup olmadığını kontrol eder"""
    new_hash = calculate_file_hash(new_file)
    for filename in os.listdir(TARGET_FOLDER):
        existing_path = os.path.join(TARGET_FOLDER, filename)
        if os.path.isfile(existing_path):
            if calculate_file_hash(existing_path) == new_hash:
                return True
    return False


def move_and_check(file_path):
    """Dosyayı kontrol ederek hedef klasöre taşır veya siler"""
    if not os.path.exists(TARGET_FOLDER):
        os.makedirs(TARGET_FOLDER)

    if is_duplicate_file(file_path):
        print(f"[DUPLICATE] {os.path.basename(file_path)} removed.")
        os.remove(file_path)
    else:
        target_path = os.path.join(TARGET_FOLDER, os.path.basename(file_path))
        shutil.move(file_path, target_path)
        print(f"[ADDED] {os.path.basename(file_path)} moved to dataset.")


class NewFileHandler(FileSystemEventHandler):
    """Yeni dosya oluşturulduğunda tetiklenen handler"""

    def on_created(self, event):
        if not event.is_directory and event.src_path.lower().endswith(SUPPORTED_EXTENSIONS):
            time.sleep(1)  # Yazma işleminin tamamlanmasını bekle
            move_and_check(event.src_path)


if __name__ == "__main__":
    print(f"[STARTED] Monitoring folder: '{SOURCE_FOLDER}'")
    if not os.path.exists(SOURCE_FOLDER):
        os.makedirs(SOURCE_FOLDER)

    event_handler = NewFileHandler()
    observer = Observer()
    observer.schedule(event_handler, SOURCE_FOLDER, recursive=False)
    observer.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()