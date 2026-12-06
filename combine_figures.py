"""Setzt zwei Prognoseabbildungen zu einer gemeinsamen Abbildung zusammen."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Eingabedateien
INPUT_H1 = Path("output/figures/chapter5/figure_5_2_forecasts_h1.png")
INPUT_H12 = Path("output/figures/chapter5/figure_5_2_forecasts_h12.png")

# Ausgabedatei
OUTPUT_FILE = Path("output/figures/chapter5/figure_5_2_forecasts_combined.png")

# Abstand und Rand
PADDING = 40
TOP_MARGIN = 70
BOTTOM_MARGIN = 20
SIDE_MARGIN = 20

# Panel-Beschriftungen
LEFT_LABEL = "(a) h = 1"
RIGHT_LABEL = "(b) h = 12"


def load_font(size):
    """Lädt nach Möglichkeit eine TrueType-Schrift, sonst Standardfont."""

    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def add_panel_label(draw, x_position, y_position, text, font):
    """Schreibt die Panel-Beschriftung oberhalb der Teilabbildung."""

    draw.text((x_position, y_position), text, fill="black", font=font)


def main():
    """Lädt beide Abbildungen und speichert eine gemeinsame Grafik."""

    # Abbildungen laden
    image_h1 = Image.open(INPUT_H1).convert("RGB")
    image_h12 = Image.open(INPUT_H12).convert("RGB")

    # Auf gleiche Höhe bringen, falls minimale Unterschiede bestehen
    target_height = min(image_h1.height, image_h12.height)

    if image_h1.height != target_height:
        new_width = int(image_h1.width * target_height / image_h1.height)
        image_h1 = image_h1.resize((new_width, target_height))

    if image_h12.height != target_height:
        new_width = int(image_h12.width * target_height / image_h12.height)
        image_h12 = image_h12.resize((new_width, target_height))

    # Gesamtgröße berechnen
    combined_width = (
        SIDE_MARGIN
        + image_h1.width
        + PADDING
        + image_h12.width
        + SIDE_MARGIN
    )
    combined_height = TOP_MARGIN + target_height + BOTTOM_MARGIN

    # Leere weiße Fläche erzeugen
    combined_image = Image.new(
        "RGB",
        (combined_width, combined_height),
        color="white",
    )

    # Positionen festlegen
    left_x = SIDE_MARGIN
    right_x = SIDE_MARGIN + image_h1.width + PADDING
    image_y = TOP_MARGIN

    # Teilabbildungen einfügen
    combined_image.paste(image_h1, (left_x, image_y))
    combined_image.paste(image_h12, (right_x, image_y))

    # Beschriftungen ergänzen
    draw = ImageDraw.Draw(combined_image)
    font = load_font(size=28)

    add_panel_label(
        draw=draw,
        x_position=left_x,
        y_position=20,
        text=LEFT_LABEL,
        font=font,
    )
    add_panel_label(
        draw=draw,
        x_position=right_x,
        y_position=20,
        text=RIGHT_LABEL,
        font=font,
    )

    # Ausgabeordner sicherstellen
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Gemeinsame Abbildung speichern
    combined_image.save(OUTPUT_FILE, dpi=(300, 300))


if __name__ == "__main__":
    main()