# Known Limitations

1. **Visible Symptoms Only:** PlantGuard analyzes color and texture visible in RGB/HSV images. Early or internal infections without visible discoloration cannot be detected.
2. **Color-Based Lesion Segmentation Ambiguity:** HSV thresholding and K-means clustering can mistake shadows, specular glare, soil specks inside the leaf boundary, or natural senescence/aging for candidate symptomatic pixels. Highlighted pixels are candidate symptoms, never confirmed biological infection.
3. **Single-Leaf Assumption:** Severity calculation assumes a single primary leaf in the frame. Multi-leaf or heavily cluttered field scenes can distort area ratios; PlantGuard warns when multiple large leaf-like components are detected.
4. **Controlled vs. Field Domain Gap:** Models trained primarily on PlantVillage (uniform studio backgrounds) typically degrade on varied-background field photos (e.g., PlantDoc). Separate evaluation metrics are reported for this reason.
5. **No Out-of-Distribution Guarantee:** Softmax confidence scores are not calibrated probabilities. Unrelated objects or unsupported plant species can still produce high softmax scores; low-confidence and entropy warnings are heuristic aids only.
6. **Experimental Severity Bands:** The bands (`0–5% Low`, `>5–20% Moderate`, `>20–40% High`, `>40% Very High`) are provisional project-defined thresholds of 2D image area, not universal agronomic standards or biological severity measurements.
7. **No Diagnostic or Treatment Authority:** PlantGuard must never be used as a substitute for expert agronomic inspection or to prescribe chemical/pesticide treatments.
