# PawPledge

A working digital fundraising system for PetFinder.my, shelters and individual rescuers.

Donors fund named units of care (a kennel day, a food week, a vaccination round) for a specific
animal. A gradient-boosted model, trained on 14,652 historical PetFinder.my listings, predicts
the probability that an animal is still waiting after 100 days; that probability, the share of
care still unfunded and the length of the plan together decide where a ringgit does the most.

Everything runs in the browser. There is no inference server and no API key: the trained model is
exported as JSON trees and evaluated in JavaScript, and the photo model runs on features computed
from a canvas render of the uploaded image.

Live site: https://daarrkkyy1261-svg.github.io/pawpledge/

## Files

- `index.html`, `pets.html`, `coach.html`, `shelter.html`, `ledger.html`, `methods.html` - the site
- `app.js` - feature encoder, tree evaluator, photo features, application logic
- `style.css` - design system
- `model_bundle.json` - the long-stay model (300 trees) plus TF-IDF assets
- `photo_model.json` - the photo model (250 trees)
- `pets.json` - 34 synthetic demo listings with openly licensed photos embedded

## Data

Training data: PetFinder.my's public Adoption Prediction starter dataset. The demo listings are
synthetic profiles sampled from that data's attribute distributions with generated names and
descriptions; no real adopter or rescuer appears. Photos are openly licensed images from Wikimedia
Commons, credited per listing in `pets.json` and on the methods page.

## Methods and limits

See `methods.html`: model tables with baselines, the honest negative result on photo embeddings,
the ranking formula, the cost arithmetic, and the parts of the system that are not built yet.

Code is MIT licensed; written documentation is CC BY 4.0.
