"""Off-topic control queries for per-document calibration.

Written in the register of government policy documents but about subjects
unrelated to disaster risk (tax, trade, curricula, sport, culture, transport
pricing ...). A plan's top-k similarity to these queries estimates how high a
score can go "by accident" in that document, which absorbs differences in
language (cross-lingual similarities run lower), document length (more
passages give higher maxima) and writing style.

None of these mention hazards, risk, emergencies, resilience, climate or
safety, so a high score for them is not evidence of DRR content.
"""

CONTROL_QUERIES = [
    "To reform the personal income tax schedule and simplify filing procedures for salaried workers",
    "To reduce import tariffs on consumer electronics under the regional free trade agreement",
    "To promote the national football league and build training academies for young athletes",
    "To expand broadband internet subscriptions and lower mobile data prices for consumers",
    "To support the film industry through co-production agreements and festival funding",
    "To regulate ride-hailing fares and licensing of private hire drivers",
    "To modernise the civil service pension scheme and retirement age rules",
    "To increase exports of processed palm oil and coffee to new markets",
    "To promote halal certification and branding of food products for export",
    "To set the minimum wage for garment factory workers and review it every two years",
    "To digitise land title registration and reduce fees for property transfers",
    "To encourage startups through venture capital tax incentives and incubators",
    "To regulate advertising of tobacco and sugary drinks to children",
    "To develop the national museum collection and digitise historical manuscripts",
    "To expand university scholarships for postgraduate study abroad",
    "To negotiate airline landing rights and open skies agreements",
    "To strengthen intellectual property protection for software and music",
    "To license commercial fishing fleets and set quotas for tuna exports",
    "To reform company law to allow single-shareholder companies",
    "To improve the national postal service and parcel delivery times",
    "To regulate interest rates on consumer credit cards and microloans",
    "To build a new national stadium for the regional games",
    "To revise the national anthem protocol and flag etiquette regulations",
    "To expand the school lunch programme menu with local fruit",
    "To raise excise duty on imported luxury cars",
    "To update the public procurement rules for office stationery and furniture",
    "To promote national language literature prizes and translation grants",
    "To streamline visa applications for foreign investors and their families",
]
