"""Veterinary knowledge base: species-specific warning signs with their sources.

STATUS: compiled from public owner-facing guidance (retrieved 2026-12-16). It has NOT been reviewed by a veterinarian. The urgency class of each
sign (RED = see a vet promptly; YELLOW = watch and mention to a vet) is a product decision derived from the wording of the cited source; it is not a
diagnosis and it is never produced or changed by any model. A veterinary review is a release gate for any claim of clinical adequacy.
"""
from __future__ import annotations

from dataclasses import dataclass

from .domains import Light

RETRIEVED = "2026-12-16"
REVIEW_STATUS = "not_reviewed_by_a_veterinarian"

SOURCES = {
    "msd_routine": {"title": "Routine Health Care of Hamsters (MSD/Merck Veterinary Manual, pet owner version; N. Antinoff, DVM, DABVP)",
                    "url": "https://www.msdvetmanual.com/all-other-pets/hamsters/routine-health-care-of-hamsters"},
    "msd_disorders": {"title": "Disorders and Diseases of Hamsters (MSD/Merck Veterinary Manual, pet owner version)",
                      "url": "https://www.msdvetmanual.com/all-other-pets/hamsters/disorders-and-diseases-of-hamsters"},
    "chewy_sick": {"title": "Signs Your Hamster Is Sick (Chewy education; K. Valdes, DVM, exotic vet)",
                   "url": "https://www.chewy.com/education/small-pet/hamster/signs-your-hamster-is-sick"},
    "chewy_eating": {"title": "Why Is My Hamster Not Eating? (Chewy education)",
                     "url": "https://www.chewy.com/education/small-pet/hamster/why-is-my-hamster-not-eating"},
    "woodgreen": {"title": "Your hamster's health: what to look out for (Wood Green, The Animals Charity)",
                  "url": "https://woodgreen.org.uk/pet-advice/hamster/your-hamsters-health-what-to-look-out-for"},
}


@dataclass(frozen=True)
class Sign:
    id: str
    domain: str
    light: Light  # YELLOW or RED only: a sign can never make something green
    en: str
    it: str
    sources: tuple[str, ...]


SIGNS: tuple[Sign, ...] = (
    Sign("breathing_trouble", "respiratory", Light.RED, "Laboured, noisy or wheezing breathing, or fast breathing at rest",
         "Respiro affannoso, rumoroso o con sibili, oppure respiro veloce a riposo", ("msd_disorders", "chewy_sick")),
    Sign("sneezing", "respiratory", Light.YELLOW, "Sneezing", "Starnuti", ("chewy_sick",)),
    Sign("bluish_skin", "respiratory", Light.RED, "Bluish tint to the skin or gums", "Pelle o gengive con tonalità bluastra", ("msd_disorders",)),
    Sign("abnormal_walk", "mobility_gait", Light.YELLOW, "Abnormal walk, limping or struggling to balance", "Andatura anomala, zoppia o difficoltà di equilibrio",
         ("msd_routine", "chewy_sick", "woodgreen")),
    Sign("pain_reluctant", "mobility_gait", Light.RED, "Seems to be in pain or does not want to move", "Sembra avere dolore o non vuole muoversi", ("msd_disorders",)),
    Sign("hunched", "posture_balance", Light.YELLOW, "Hunched posture or hunched back", "Postura incurvata o schiena arcuata", ("msd_routine", "chewy_sick", "chewy_eating")),
    Sign("low_energy", "activity_rest", Light.YELLOW, "Unusually low energy or inactivity", "Energia insolitamente bassa o inattività",
         ("msd_routine", "chewy_sick", "msd_disorders")),
    Sign("eye_discharge", "face", Light.YELLOW, "Discharge from the eyes, ears or nose, squinting or dull eyes", "Secrezioni da occhi, orecchie o naso, occhi socchiusi o spenti",
         ("msd_routine", "chewy_sick")),
    Sign("eye_bulging", "face", Light.RED, "An eyeball bulging out of the socket (emergency)", "Un occhio che sporge dall'orbita (emergenza)", ("msd_disorders",)),
    Sign("hair_loss", "coat_condition", Light.YELLOW, "Hair loss, thinning or scruffy coat", "Perdita o diradamento del pelo, pelo arruffato", ("msd_routine", "chewy_sick", "woodgreen")),
    Sign("lumps_wounds", "coat_condition", Light.YELLOW, "Lumps under the skin, wounds, red or flaky skin or constant itching", "Noduli sotto la pelle, ferite, pelle rossa o con forfora, prurito continuo",
         ("chewy_sick", "woodgreen")),
    Sign("not_eating", "feeding_hydration", Light.RED, "Has eaten little or nothing for 12 to 24 hours", "Ha mangiato poco o niente per 12-24 ore", ("chewy_eating",)),
    Sign("appetite_down", "feeding_hydration", Light.YELLOW, "Reduced appetite, drooling or trouble chewing", "Appetito ridotto, bava o difficoltà a masticare", ("msd_routine", "chewy_sick")),
    Sign("thirst_up", "feeding_hydration", Light.YELLOW, "Noticeably increased drinking or urination", "Beve o urina molto più del solito", ("woodgreen",)),
    Sign("aggressive_new", "behaviour", Light.YELLOW, "New aggression, hiding or a clear change of usual behaviour", "Aggressività nuova, nascondersi o un netto cambiamento del comportamento abituale",
         ("msd_routine",)),
    Sign("diarrhoea", "elimination", Light.RED, "Diarrhoea or wet, matted fur around the tail and belly (\"wet tail\")", "Diarrea o pelo bagnato e annodato attorno a coda e pancia (\"coda bagnata\")",
         ("msd_disorders", "chewy_sick", "chewy_eating")),
    Sign("prolapse", "elimination", Light.RED, "Part of the intestine sticking out of the anus (emergency)", "Parte dell'intestino che esce dall'ano (emergenza)", ("msd_disorders",)),
    Sign("urine_feces_change", "elimination", Light.YELLOW, "Changes in urine or droppings", "Cambiamenti nelle urine o nelle feci", ("msd_routine",)),
)

SIGN_BY_ID = {s.id: s for s in SIGNS}

# Weight rule: PRODUCT PARAMETERS, not clinical evidence and not veterinary-reviewed. They only decide when the app asks the owner to pay attention.
# Sources say that weight loss is an early sign of illness and that weighing regularly helps (MSD routine care; Wood Green); none gives a percentage.
WEIGHT_YELLOW_DROP = 0.05  # 5 % below the personal baseline
WEIGHT_RED_DROP = 0.10  # 10 % below the personal baseline
WEIGHT_MIN_POINTS = 3  # baseline needs at least this many earlier measurements
WEIGHT_BASELINE_DAYS = 60
WEIGHT_PARAMETER_NOTE = "5 % / 10 % below the personal baseline are product parameters (not clinical evidence, not veterinary-reviewed)."

GENERAL_GUIDANCE = {
    "en": ["Hamsters hide signs of illness for as long as they can, so small changes matter.",
           "Weigh your hamster regularly on a small kitchen scale and note the date.",
           "Find a veterinarian who treats hamsters or exotic small mammals before you need one."],
    "it": ["I criceti nascondono i segni di malattia il più a lungo possibile: i piccoli cambiamenti contano.",
           "Pesa il criceto regolarmente con una piccola bilancia da cucina e annota la data.",
           "Individua un veterinario che curi criceti o piccoli mammiferi esotici prima di averne bisogno."],
}
VET_ADVICE = {
    Light.RED: {"en": "One or more warning signs need a veterinarian's attention. Contact a vet who treats hamsters now, and say which signs you saw and when.",
                "it": "Uno o più segnali richiedono l'attenzione di un veterinario. Contatta subito un veterinario che curi criceti, indicando quali segnali hai visto e da quando."},
    Light.YELLOW: {"en": "Something deserves attention. Observe closely, note it in the diary, and ask a vet if it continues or gets worse.",
                   "it": "Qualcosa merita attenzione. Osserva con cura, annotalo nel diario e chiedi a un veterinario se continua o peggiora."},
    Light.GREEN: {"en": "No warning sign was reported in the domains you checked. This is not a medical assessment.",
                  "it": "Nessun segnale d'allarme riportato nei settori controllati. Non è una valutazione medica."},
    Light.GREY: {"en": "Not enough information yet. Do a quick check-in to fill this in.", "it": "Informazioni insufficienti. Fai un controllo rapido per completare."},
}
