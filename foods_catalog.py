"""
🍕 Food Calorie Estimator — Foods Catalog
==========================================
Curated list of ~250 common foods for CLIP zero-shot recognition.

Each food has 3 fields:
  - prompt        : text used by CLIP (works best as "a photo of {food}")
  - display       : pretty name shown in the UI
  - usda_searches : ordered list of search terms to find a USDA match
                    (we try them in order and pick the first hit)

Why a curated list and not the whole USDA dataset?
  USDA has 8,789 entries — many are weird industrial items
  (e.g. "Cornstarch", "Soup, condensed, mushroom, dry mix") that
  CLIP cannot identify from a photo. A focused catalog gives
  drastically better real-world accuracy.
"""

# Each tuple = (clip_prompt, display_name, [usda_search_terms])
FOODS_CATALOG = [
    # ── Fruits ────────────────────────────────────────────
    ("a photo of an apple",          "Apple",           ["apples", "apple"]),
    ("a photo of a banana",          "Banana",          ["bananas", "banana"]),
    ("a photo of an orange",         "Orange",          ["oranges", "orange juice"]),
    ("a photo of strawberries",      "Strawberries",    ["strawberries", "strawberry"]),
    ("a photo of grapes",            "Grapes",          ["grapes"]),
    ("a photo of watermelon",        "Watermelon",      ["watermelon"]),
    ("a photo of a pineapple",       "Pineapple",       ["pineapple"]),
    ("a photo of a mango",           "Mango",           ["mangos", "mango"]),
    ("a photo of a peach",           "Peach",           ["peaches", "peach"]),
    ("a photo of a pear",            "Pear",            ["pears", "pear"]),
    ("a photo of cherries",          "Cherries",        ["cherries", "cherry"]),
    ("a photo of blueberries",       "Blueberries",     ["blueberries", "blueberry"]),
    ("a photo of raspberries",       "Raspberries",     ["raspberries", "raspberry"]),
    ("a photo of a kiwi fruit",      "Kiwi",            ["kiwifruit", "kiwi"]),
    ("a photo of a lemon",           "Lemon",           ["lemons", "lemon"]),
    ("a photo of an avocado",        "Avocado",         ["avocados", "avocado"]),
    ("a photo of a pomegranate",     "Pomegranate",     ["pomegranates", "pomegranate"]),
    ("a photo of a papaya",          "Papaya",          ["papayas", "papaya"]),
    ("a photo of dried dates",       "Dates",           ["dates"]),
    ("a photo of figs",              "Figs",            ["figs"]),

    # ── Vegetables ────────────────────────────────────────
    ("a photo of a tomato",          "Tomato",          ["tomatoes, raw", "tomato"]),
    ("a photo of a cucumber",        "Cucumber",        ["cucumber, with peel, raw", "cucumber, raw"]),
    ("a photo of a carrot",          "Carrot",          ["carrots, raw", "carrot, raw"]),
    ("a photo of broccoli",          "Broccoli",        ["broccoli, raw", "broccoli"]),
    ("a photo of cauliflower",       "Cauliflower",     ["cauliflower, raw", "cauliflower"]),
    ("a photo of a bell pepper",     "Bell Pepper",     ["peppers, sweet", "pepper"]),
    ("a photo of an onion",          "Onion",           ["onions, raw", "onion, raw"]),
    ("a photo of garlic",            "Garlic",          ["garlic, raw", "garlic"]),
    ("a photo of lettuce",           "Lettuce",         ["lettuce, romaine, raw", "lettuce"]),
    ("a photo of spinach",           "Spinach",         ["spinach, raw", "spinach"]),
    ("a photo of cabbage",           "Cabbage",         ["cabbage, raw", "cabbage"]),
    ("a photo of mushrooms",         "Mushrooms",       ["mushrooms, white, raw", "mushroom"]),
    ("a photo of corn on the cob",   "Corn",            ["corn, sweet, yellow, raw", "corn"]),
    ("a photo of green peas",        "Peas",            ["peas, green, raw", "pea"]),
    ("a photo of green beans",       "Green Beans",     ["beans, snap, green, raw", "green bean"]),
    ("a photo of an eggplant",       "Eggplant",        ["eggplant, raw", "eggplant"]),
    ("a photo of a zucchini",        "Zucchini",        ["squash, summer, zucchini", "zucchini"]),
    ("a photo of a sweet potato",    "Sweet Potato",    ["sweet potato, raw", "sweet potato"]),
    ("a photo of a potato",          "Potato",          ["potatoes, raw", "potato, raw"]),
    ("a photo of asparagus",         "Asparagus",       ["asparagus, raw", "asparagus"]),
    ("a photo of celery",            "Celery",          ["celery, raw", "celery"]),
    ("a photo of pumpkin",           "Pumpkin",         ["pumpkin, raw", "pumpkin"]),
    ("a photo of radishes",          "Radish",          ["radishes, raw", "radish"]),
    ("a photo of beets",             "Beets",           ["beets, raw", "beet"]),
    ("a photo of kale",              "Kale",            ["kale, raw", "kale"]),

    # ── Meat & Poultry ────────────────────────────────────
    ("a photo of grilled chicken breast", "Chicken Breast", ["chicken, broilers or fryers, breast, meat only, cooked, roasted", "chicken breast"]),
    ("a photo of fried chicken",     "Fried Chicken",   ["chicken, fried", "fried chicken"]),
    ("a photo of chicken wings",     "Chicken Wings",   ["wing, meat", "chicken, wing", "chicken"]),
    ("a photo of a steak",           "Steak",           ["beef, loin, top loin steak, boneless, lip on, cooked", "beef steak", "steak"]),
    ("a photo of ground beef",       "Ground Beef",     ["beef, ground, 80% lean, cooked", "ground beef"]),
    ("a photo of pork ribs",         "Pork Ribs",       ["pork, ribs", "pork, loin", "pork"]),
    ("a photo of a pork chop",       "Pork Chop",       ["pork, fresh, loin, top loin (chops), cooked", "pork chop"]),
    ("a photo of bacon",             "Bacon",           ["pork, cured, bacon, cooked", "bacon"]),
    ("a photo of ham",               "Ham",             ["ham, sliced, regular", "ham"]),
    ("a photo of a sausage",         "Sausage",         ["sausage, italian, pork, cooked", "sausage"]),
    ("a photo of lamb meat",         "Lamb",            ["lamb, domestic, loin, cooked", "lamb"]),
    ("a photo of a turkey",          "Turkey",          ["turkey, whole, meat only, cooked, roasted", "turkey"]),
    ("a photo of a hot dog",         "Hot Dog",         ["frankfurter, beef", "hot dog"]),
    ("a photo of meatballs",         "Meatballs",       ["beef, ground, meatballs", "meatball"]),
    ("a photo of a hamburger",       "Hamburger",       ["mcdonald's, hamburger", "hamburger"]),
    ("a photo of a cheeseburger",    "Cheeseburger",    ["mcdonald's, cheeseburger", "cheeseburger"]),

    # ── Seafood ───────────────────────────────────────────
    ("a photo of salmon fillet",     "Salmon",          ["fish, salmon, atlantic, farmed, cooked", "salmon"]),
    ("a photo of tuna fish",         "Tuna",            ["fish, tuna, fresh, bluefin, cooked", "tuna"]),
    ("a photo of shrimp",            "Shrimp",          ["crustaceans, shrimp, cooked", "shrimp"]),
    ("a photo of lobster",           "Lobster",         ["crustaceans, lobster, northern, cooked", "lobster"]),
    ("a photo of crab",              "Crab",            ["crustaceans, crab, blue, cooked", "crab"]),
    ("a photo of sushi",             "Sushi Roll",      ["sushi", "salmon, atlantic, raw", "rice"]),
    ("a photo of fried fish",        "Fried Fish",      ["fish, cod, atlantic, cooked", "fried fish", "fish"]),
    ("a photo of oysters",           "Oysters",         ["mollusks", "clam", "fish, raw"]),
    ("a photo of squid calamari",    "Calamari",        ["mollusks, squid, mixed species, cooked", "squid"]),
    ("a photo of mussels",           "Mussels",         ["mollusks, mussel, blue, cooked", "mussel"]),
    ("a photo of scallops",          "Scallops",        ["mollusks, scallop, mixed species, cooked", "scallop"]),
    ("a photo of sardines",          "Sardines",        ["fish, sardine, atlantic, canned in oil", "sardine"]),

    # ── Eggs & Dairy ──────────────────────────────────────
    ("a photo of fried eggs",        "Fried Eggs",      ["egg, fried", "egg, whole, raw", "egg"]),
    ("a photo of scrambled eggs",    "Scrambled Eggs",  ["egg, scrambled", "egg, whole, raw", "egg"]),
    ("a photo of a boiled egg",      "Boiled Egg",      ["egg, hard-boiled", "egg, whole, raw", "egg"]),
    ("a photo of an omelette",       "Omelette",        ["egg, omelet", "egg, whole, raw", "egg"]),
    ("a photo of milk",              "Milk",            ["milk, whole, 3.25% milkfat", "milk"]),
    ("a photo of cheddar cheese",    "Cheddar Cheese",  ["cheese, cheddar", "cheddar"]),
    ("a photo of mozzarella cheese", "Mozzarella",      ["cheese, mozzarella, whole milk", "mozzarella"]),
    ("a photo of yogurt",            "Yogurt",          ["yogurt, plain, whole milk", "yogurt"]),
    ("a photo of butter",            "Butter",          ["butter, salted", "butter"]),
    ("a photo of cream cheese",      "Cream Cheese",    ["cheese, cream", "cream cheese"]),
    ("a photo of feta cheese",       "Feta Cheese",     ["cheese, feta", "feta"]),
    ("a photo of parmesan cheese",   "Parmesan",        ["cheese, parmesan, hard", "parmesan"]),
    ("a photo of cottage cheese",    "Cottage Cheese",  ["cheese, cottage", "cottage"]),

    # ── Grains & Carbs ────────────────────────────────────
    ("a photo of white rice",        "White Rice",      ["rice, white, long-grain, regular, cooked", "white rice"]),
    ("a photo of brown rice",        "Brown Rice",      ["rice, brown, long-grain, cooked", "brown rice"]),
    ("a photo of pasta spaghetti",   "Spaghetti",       ["pasta, cooked", "spaghetti"]),
    ("a photo of bread loaf",        "Bread",           ["bread, white, commercially prepared", "bread"]),
    ("a photo of a bagel",           "Bagel",           ["bagels, plain", "bagel"]),
    ("a photo of a croissant",       "Croissant",       ["croissants, butter", "croissant"]),
    ("a photo of toast",             "Toast",           ["bread, toasted", "toast"]),
    ("a photo of a tortilla",        "Tortilla",        ["tortillas, ready-to-bake or fry, flour", "tortilla"]),
    ("a photo of noodles",           "Noodles",         ["noodles, egg, cooked", "noodle"]),
    ("a photo of oatmeal",           "Oatmeal",         ["cereals, oats, regular, cooked", "oatmeal"]),
    ("a photo of cereal",            "Cereal",          ["cereals ready-to-eat, corn flakes", "cereal"]),
    ("a photo of granola",           "Granola",         ["cereals ready-to-eat, granola", "granola"]),
    ("a photo of quinoa",            "Quinoa",          ["quinoa, cooked", "quinoa"]),
    ("a photo of couscous",          "Couscous",        ["couscous, cooked", "couscous"]),
    ("a photo of a pretzel",         "Pretzel",         ["pretzels, hard, plain, salted", "pretzel"]),
    ("a photo of crackers",          "Crackers",        ["crackers, saltines", "cracker"]),
    ("a photo of popcorn",           "Popcorn",         ["snacks, popcorn, air-popped", "popcorn"]),
    ("a photo of a muffin",          "Muffin",          ["muffins, blueberry", "muffin"]),
    ("a photo of pita bread",        "Pita Bread",      ["bread, pita, white", "pita"]),
    ("a photo of a baguette",        "Baguette",        ["bread, french or vienna", "baguette"]),

    # ── Legumes & Nuts ────────────────────────────────────
    ("a photo of beans",             "Beans",           ["beans, black, mature seeds, cooked", "black beans"]),
    ("a photo of chickpeas",         "Chickpeas",       ["chickpeas (garbanzo beans), mature seeds, cooked", "chickpea"]),
    ("a photo of lentils",           "Lentils",         ["lentils, mature seeds, cooked", "lentil"]),
    ("a photo of kidney beans",      "Kidney Beans",    ["beans, kidney, red, mature seeds, cooked", "kidney bean"]),
    ("a photo of peanuts",           "Peanuts",         ["peanuts, all types", "peanuts, raw", "peanut"]),
    ("a photo of almonds",           "Almonds",         ["nuts, almonds", "almond"]),
    ("a photo of cashews",           "Cashews",         ["nuts, cashew nuts, raw", "cashew"]),
    ("a photo of walnuts",           "Walnuts",         ["nuts, walnuts, english", "walnut"]),
    ("a photo of pistachios",        "Pistachios",      ["nuts, pistachio nuts, raw", "pistachio"]),
    ("a photo of hazelnuts",         "Hazelnuts",       ["nuts, hazelnuts or filberts", "hazelnut"]),
    ("a photo of tofu",              "Tofu",            ["tofu, raw, regular", "tofu"]),
    ("a photo of edamame",           "Edamame",         ["soybeans, green, raw", "edamame"]),

    # ── Pizza, Pasta & Italian ────────────────────────────
    ("a photo of cheese pizza",      "Cheese Pizza",    ["cheese pizza", "pizza", "pizza hut"]),
    ("a photo of pepperoni pizza",   "Pepperoni Pizza", ["pepperoni pizza", "pizza, meat", "pizza"]),
    ("a photo of pasta with sauce",  "Pasta Bolognese", ["pasta with meat", "spaghetti, with", "pasta, cooked"]),
    ("a photo of lasagna",           "Lasagna",         ["lasagna, with meat", "lasagna"]),
    ("a photo of macaroni and cheese","Mac and Cheese", ["macaroni and cheese", "macaroni"]),
    ("a photo of ravioli",           "Ravioli",         ["ravioli, cheese-filled", "ravioli"]),
    ("a photo of risotto",           "Risotto",         ["rice, white, with cheese", "risotto"]),
    ("a photo of garlic bread",      "Garlic Bread",    ["garlic bread", "bread, garlic"]),

    # ── Burgers, Sandwiches, Fast Food ────────────────────
    ("a photo of french fries",      "French Fries",    ["potatoes, french fried, cooked", "french fries"]),
    ("a photo of a sandwich",        "Sandwich",        ["sandwich, ham and cheese", "sandwich"]),
    ("a photo of a hot dog with bun","Hot Dog (Bun)",   ["hot dog, on bun", "frankfurter"]),
    ("a photo of a burrito",         "Burrito",         ["burrito, with beans and meat", "burrito"]),
    ("a photo of tacos",             "Tacos",           ["taco, with meat and cheese", "taco"]),
    ("a photo of a quesadilla",      "Quesadilla",      ["quesadilla, with cheese", "quesadilla"]),
    ("a photo of nachos",            "Nachos",          ["snacks, tortilla chips, nacho-cheese", "nacho"]),
    ("a photo of onion rings",       "Onion Rings",     ["onion rings, breaded, fried", "onion rings"]),
    ("a photo of chicken nuggets",   "Chicken Nuggets", ["chicken, nuggets", "chicken nugget"]),
    ("a photo of fried chicken wings","Buffalo Wings",  ["chicken, wing, meat and skin, cooked, fried", "buffalo wing"]),
    ("a photo of a wrap",            "Wrap",            ["sandwich, wrap, with chicken and vegetables", "wrap"]),
    ("a photo of a sub sandwich",    "Sub Sandwich",    ["subway, 6-inch sub", "submarine sandwich"]),

    # ── Asian Food ────────────────────────────────────────
    ("a photo of fried rice",        "Fried Rice",      ["rice, fried", "fried rice"]),
    ("a photo of pad thai",          "Pad Thai",        ["pad thai", "noodles, rice", "rice noodle"]),
    ("a photo of ramen noodles",     "Ramen",           ["soup, ramen noodle", "ramen"]),
    ("a photo of pho noodle soup",   "Pho",             ["soup, beef noodle", "pho"]),
    ("a photo of dim sum dumplings", "Dumplings",       ["dumpling, asian", "dumpling"]),
    ("a photo of spring rolls",      "Spring Rolls",    ["spring roll", "egg roll", "rice paper"]),
    ("a photo of egg rolls",         "Egg Rolls",       ["egg roll", "spring roll"]),
    ("a photo of stir fry",          "Stir Fry",        ["vegetables, mixed", "broccoli, cooked"]),
    ("a photo of curry",             "Curry",           ["curry, with rice", "curry"]),
    ("a photo of chow mein",         "Chow Mein",       ["chow mein, chicken", "chow mein"]),
    ("a photo of teriyaki chicken",  "Teriyaki Chicken",["chicken, teriyaki", "teriyaki"]),
    ("a photo of kimchi",            "Kimchi",          ["kimchi", "korean cabbage"]),
    ("a photo of miso soup",         "Miso Soup",       ["soup, miso", "miso"]),
    ("a photo of falafel",           "Falafel",         ["falafel", "chickpea patty"]),
    ("a photo of hummus",            "Hummus",          ["hummus", "chickpea dip"]),
    ("a photo of tabbouleh salad",   "Tabbouleh",       ["tabbouleh", "bulgur"]),
    ("a photo of shawarma",          "Shawarma",        ["gyro", "lamb, cooked", "chicken, breast"]),

    # ── Salads & Soups ────────────────────────────────────
    ("a photo of a green salad",     "Green Salad",     ["lettuce, raw", "salad, side", "salad"]),
    ("a photo of a caesar salad",    "Caesar Salad",    ["caesar", "salad, chicken", "salad"]),
    ("a photo of a greek salad",     "Greek Salad",     ["feta", "salad, side", "salad"]),
    ("a photo of a fruit salad",     "Fruit Salad",     ["fruit salad", "fruit cocktail"]),
    ("a photo of coleslaw",          "Coleslaw",        ["coleslaw, with dressing", "coleslaw"]),
    ("a photo of a tomato soup",     "Tomato Soup",     ["soup, tomato", "tomato soup"]),
    ("a photo of chicken soup",      "Chicken Soup",    ["soup, chicken noodle", "chicken soup"]),
    ("a photo of mushroom soup",     "Mushroom Soup",   ["soup, mushroom", "mushroom soup"]),
    ("a photo of vegetable soup",    "Vegetable Soup",  ["soup, vegetable", "vegetable soup"]),
    ("a photo of clam chowder",      "Clam Chowder",    ["soup, clam chowder, new england", "clam chowder"]),
    ("a photo of chili",             "Chili",           ["chili con carne, with beans", "chili"]),

    # ── Desserts & Sweets ─────────────────────────────────
    ("a photo of chocolate cake",    "Chocolate Cake",  ["chocolate cake", "cake, chocolate"]),
    ("a photo of vanilla cake",      "Vanilla Cake",    ["white cake", "cake, white", "cake"]),
    ("a photo of cheesecake",        "Cheesecake",      ["cheesecake"]),
    ("a photo of carrot cake",       "Carrot Cake",     ["cake", "muffin"]),
    ("a photo of red velvet cake",   "Red Velvet",      ["red velvet", "chocolate cake", "cake"]),
    ("a photo of a cupcake",         "Cupcake",         ["cupcake", "muffin, blueberry", "cake"]),
    ("a photo of brownies",          "Brownies",        ["brownies, prepared from recipe", "brownie"]),
    ("a photo of cookies",           "Cookies",         ["cookies, chocolate chip", "cookie"]),
    ("a photo of donuts",            "Donut",           ["doughnuts", "donut"]),
    ("a photo of a pie slice",       "Pie",             ["pie, apple, prepared from recipe", "pie"]),
    ("a photo of apple pie",         "Apple Pie",       ["pie, apple, prepared from recipe", "apple pie"]),
    ("a photo of pumpkin pie",       "Pumpkin Pie",     ["pie, pumpkin", "pumpkin pie"]),
    ("a photo of ice cream",         "Ice Cream",       ["ice cream, vanilla", "ice cream"]),
    ("a photo of chocolate",         "Chocolate",       ["candies, chocolate, dark", "chocolate"]),
    ("a photo of pancakes",          "Pancakes",        ["pancakes, plain, prepared from recipe", "pancake"]),
    ("a photo of waffles",           "Waffles",         ["waffles, plain, prepared from recipe", "waffle"]),
    ("a photo of french toast",      "French Toast",    ["french toast, prepared from recipe", "french toast"]),
    ("a photo of a chocolate bar",   "Chocolate Bar",   ["candies, milk chocolate", "chocolate bar"]),
    ("a photo of marshmallows",      "Marshmallows",    ["candies, marshmallows", "marshmallow"]),
    ("a photo of jellybeans",        "Jellybeans",      ["candies, jellybeans", "jelly bean"]),
    ("a photo of caramel candy",     "Caramel",         ["candies, caramels", "caramel"]),
    ("a photo of tiramisu dessert",  "Tiramisu",        ["tiramisu", "cheesecake", "cake"]),
    ("a photo of creme brulee",      "Creme Brulee",    ["egg custards", "custard, dessert", "pudding"]),
    ("a photo of pudding",           "Pudding",         ["puddings, chocolate", "pudding"]),
    ("a photo of macarons",          "Macarons",        ["macaroons", "cookies"]),

    # ── Beverages ─────────────────────────────────────────
    ("a photo of coffee",            "Coffee",          ["beverages, coffee, brewed", "coffee"]),
    ("a photo of tea",               "Tea",             ["beverages, tea, hot, brewed", "tea"]),
    ("a photo of orange juice",      "Orange Juice",    ["orange juice, raw", "orange juice"]),
    ("a photo of apple juice",       "Apple Juice",     ["apple juice, canned or bottled", "apple juice"]),
    ("a photo of soda cola",         "Cola",            ["beverages, carbonated, cola", "cola"]),
    ("a photo of beer",              "Beer",            ["alcoholic beverage, beer, regular", "beer"]),
    ("a photo of red wine",          "Wine",            ["alcoholic beverage, wine, table, red", "wine"]),
    ("a photo of a smoothie",        "Smoothie",        ["smoothie, fruit", "smoothie"]),
    ("a photo of a milkshake",       "Milkshake",       ["beverages, milkshake, vanilla", "milkshake"]),
    ("a photo of lemonade",          "Lemonade",        ["beverages, lemonade", "lemonade"]),
    ("a photo of hot chocolate",     "Hot Chocolate",   ["cocoa", "chocolate beverage", "milk"]),

    # ── Breakfast Items ───────────────────────────────────
    ("a photo of a breakfast burrito","Breakfast Burrito",["breakfast burrito", "burrito"]),
    ("a photo of bacon and eggs",    "Bacon & Eggs",    ["pork, cured, bacon, cooked", "bacon"]),
    ("a photo of avocado toast",     "Avocado Toast",   ["avocados, raw", "bread, toasted"]),

    # ── International ─────────────────────────────────────
    ("a photo of paella",            "Paella",          ["paella", "rice, white, cooked", "rice"]),
    ("a photo of bibimbap",          "Bibimbap",        ["rice, white, cooked", "rice"]),
    ("a photo of gnocchi",           "Gnocchi",         ["gnocchi", "pasta, cooked"]),
    ("a photo of moussaka",          "Moussaka",        ["eggplant, cooked", "lamb, cooked"]),
    ("a photo of biryani rice",      "Biryani",         ["rice, white, cooked", "chicken, cooked"]),
    ("a photo of samosa",            "Samosa",          ["potato, baked", "potato"]),
    ("a photo of empanada",          "Empanada",        ["empanada", "beef, cooked"]),
    ("a photo of fish and chips",    "Fish & Chips",    ["cod, atlantic, cooked", "fish, cooked"]),
    ("a photo of chicken curry",     "Chicken Curry",   ["chicken, breast, cooked", "chicken, cooked"]),

    # ── Snacks ────────────────────────────────────────────
    ("a photo of potato chips",      "Potato Chips",    ["snacks, potato chips, plain, salted", "potato chip"]),
    ("a photo of tortilla chips",    "Tortilla Chips",  ["snacks, tortilla chips, plain", "tortilla chip"]),
    ("a photo of trail mix",         "Trail Mix",       ["snacks, trail mix, regular", "trail mix"]),
    ("a photo of beef jerky",        "Beef Jerky",      ["beef, jerky", "jerky"]),
    ("a photo of a granola bar",     "Granola Bar",     ["snacks, granola bars", "granola bar"]),
    ("a photo of a protein bar",     "Protein Bar",     ["snacks, granola bars, hard, plain", "protein bar"]),

    # ── Spreads & Sauces ──────────────────────────────────
    ("a photo of peanut butter",     "Peanut Butter",   ["peanut butter, smooth style", "peanut butter"]),
    ("a photo of jelly jam",         "Jam",             ["jellies, no sugar added", "jam"]),
    ("a photo of honey",             "Honey",           ["honey", "honey, raw"]),
    ("a photo of maple syrup",       "Maple Syrup",     ["syrups, maple", "maple syrup"]),
    ("a photo of ketchup",           "Ketchup",         ["catsup", "ketchup"]),
    ("a photo of mayonnaise",        "Mayonnaise",      ["salad dressing, mayonnaise, regular", "mayonnaise"]),
    ("a photo of mustard",           "Mustard",         ["mustard, prepared, yellow", "mustard"]),
    ("a photo of olive oil",         "Olive Oil",       ["oil, olive, salad or cooking", "olive oil"]),
    ("a photo of guacamole",         "Guacamole",       ["avocados", "avocado"]),
    ("a photo of salsa",             "Salsa",           ["sauce, salsa, ready-to-serve", "salsa"]),
]


def get_clip_prompts():
    """Return list of CLIP prompts for text encoding."""
    return [item[0] for item in FOODS_CATALOG]


def get_display_names():
    """Return list of pretty display names."""
    return [item[1] for item in FOODS_CATALOG]


def get_usda_searches(index):
    """Return USDA search terms for the catalog item at `index`."""
    return FOODS_CATALOG[index][2]
