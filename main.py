import cv2
import numpy as np
import urllib.request
import matplotlib.pyplot as plt

# wczytanie obrazu zdalnego
url = "https://images.unsplash.com/photo-1444464666168-49d633b86797?w=800&auto=format&fit=crop&q=60&ixlib=rb-4.0.3&ixid=M3wxMjA3fDB8MHxzZWFyY2h8MXx8YmlyZHxlbnwwfHwwfHx8Mg%3D%3D"

# wczytanie zdalnego obrazu z użyciem urllib
resp = urllib.request.urlopen(url)
image_array = np.asarray(bytearray(resp.read()), dtype=np.uint8)
image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

# wyswietlenie oryginalnego obrazu 
plt.figure(figsize=(6,4))
plt.title("Oryginalny obraz")
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()

# zmiana rozdzielczosci o 50% i konwersja
height, width = image.shape[:2]
new_size = (width // 2, height // 2)
image_resized = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
gray = cv2.cvtColor(image_resized, cv2.COLOR_BGR2GRAY)

# obrót o 90 stoponi 
rotated = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)

# wyswietlenie obrazu koncowego
plt.figure(figsize=(5,5))
plt.title("Obraz po przetwarzaniu (zmniejszony, grayscale, obrócony)")
plt.imshow(rotated, cmap='gray')
plt.axis("off")
plt.show()

# wyswietlenie macierzy obrazu 
print("Macierz obrazu (fragment):")
print(rotated[:10, :10])  # pokazujemy tylko fragment, żeby nie zalewać konsoli
print(f"\nRozmiar macierzy: {rotated.shape}")
