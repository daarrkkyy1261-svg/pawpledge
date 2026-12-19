# PawPledge

A working digital fundraising system for PetFinder.my, shelters and individual rescuers.

Donors fund named units of care (a kennel day, a food week, a vaccination round) for a specific
animal. A gradient-boosted model, trained on 14,652 historical PetFinder.my listings, predicts the
probability that an animal is still waiting after 100 days; that probability, the share of care
still unfunded and the length of the plan together decide where a ringgit does the most.

Everything runs in the browser. There is no inference server and no API key: the trained model is
exported as JSON trees and evaluated in JavaScript, and the photo model runs on features computed
from a canvas render of the uploaded image.

- **Live site:** https://pawpledge-chi.vercel.app
- **Walkthrough (82 s, narrated):** https://pawpledge-chi.vercel.app/watch.html
- Mirror on GitHub Pages: https://daarrkkyy1261-svg.github.io/pawpledge/

## Files

- `index.html`, `pets.html`, `coach.html`, `shelter.html`, `ledger.html`, `methods.html` - the site
- `watch.html` - the narrated walkthrough
- `app.js` - feature encoder, tree evaluator, photo features, application logic
- `style.css` - design system
- `model_meta.json` and `trees_1.json` … `trees_5.json` - the long-stay model's trees and the TF-IDF assets
- `photo_model.json` - the photo model (250 trees)
- `pets.json` + `pets_cats.json` - 24 synthetic demo listings (16 dogs, 8 cats) with openly licensed photos embedded
- `pawpledge-analysis.ipynb` - the analysis notebook behind every number in the writeup; it runs on all 14,993 starter rows, so a few figures differ from the shipped model's in the third decimal

## Data

Training data: PetFinder.my's public Adoption Prediction starter dataset. The demo listings are
synthetic profiles sampled from that data's attribute distributions with generated names and
descriptions; no real adopter or rescuer appears. Photos are openly licensed images from Wikimedia
Commons, credited per listing in `pets.json` and on the methods page.

## Methods and limits

See `methods.html`: model tables with baselines, the honest negative result on photo embeddings,
the ranking formula, the cost arithmetic against expected funds raised, and the parts of the system
that are not built yet.

Code is MIT licensed; written documentation is CC BY 4.0.
