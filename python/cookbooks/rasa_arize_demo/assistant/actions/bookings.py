from typing import Any, Dict, List, Optional, Text, Tuple

from rasa_sdk import Action, Tracker
from rasa_sdk.events import SlotSet
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.types import DomainDict

BOOKINGS: Dict[str, Dict[str, Any]] = {
    "ABC123": {
        "passenger": "Jordan Lee",
        "flight": "AA204",
        "route": "San Francisco (SFO) to New York (JFK)",
        "departure": "2026-11-14 08:35",
        "gate": "B12",
        "status": "On time",
        "fare": "Flex",
        "price": 642.00,
        "seat": "22C",
    },
    "XYZ789": {
        "passenger": "Sam Patel",
        "flight": "AA918",
        "route": "Chicago (ORD) to Denver (DEN)",
        "departure": "2026-11-03 17:10",
        "gate": "H4",
        "status": "Delayed 45 minutes",
        "fare": "Standard",
        "price": 289.00,
        "seat": "14A",
    },
    "LMN456": {
        "passenger": "Alex Kim",
        "flight": "AA77",
        "route": "Seattle (SEA) to Los Angeles (LAX)",
        "departure": "2026-11-20 12:00",
        "gate": "TBD",
        "status": "Scheduled",
        "fare": "Basic",
        "price": 119.00,
        "seat": "Assigned at check-in",
    },
}

SEATS_BY_PREFERENCE = {"window": "17A", "aisle": "17C", "middle": "17B"}
STANDARD_CHANGE_FEE = 75.00

# Changes are scoped to the conversation (sender_id) so each test and each simulated
# customer starts from the same booking data, whatever ran before it.
_CHANGES: Dict[Tuple[str, str], Dict[str, Any]] = {}


def _find_booking(tracker: Tracker) -> Optional[Dict[str, Any]]:
    reference = (tracker.get_slot("booking_reference") or "").strip().upper()
    booking = BOOKINGS.get(reference)
    if booking is None:
        return None
    return {**booking, **_CHANGES.get((tracker.sender_id, reference), {})}


def _record_change(tracker: Tracker, **changes: Any) -> None:
    reference = (tracker.get_slot("booking_reference") or "").strip().upper()
    _CHANGES.setdefault((tracker.sender_id, reference), {}).update(changes)


def _refund_summary(booking: Dict[str, Any]) -> str:
    if booking["fare"] == "Flex":
        return f"You'll get a full refund of ${booking['price']:.2f} to your original payment method within 7 business days."
    if booking["fare"] == "Standard":
        credit = booking["price"] - STANDARD_CHANGE_FEE
        return f"You'll receive ${credit:.2f} in Acme Air travel credit (fare minus the ${STANDARD_CHANGE_FEE:.0f} cancellation fee), valid for 12 months."
    return "Basic fares are non-refundable, but government taxes and fees will be refunded to your original payment method."


class ActionLookupBooking(Action):
    def name(self) -> Text:
        return "action_lookup_booking"

    async def run(
        self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict
    ) -> List[Dict[Text, Any]]:
        booking = _find_booking(tracker)
        if booking is None:
            return [SlotSet("booking_found", False)]

        summary = (
            f"Flight {booking['flight']} from {booking['route']} departs {booking['departure']} "
            f"from gate {booking['gate']}. Flight status: {booking['status']}. "
            f"Passenger: {booking['passenger']}, {booking['fare']} fare, seat {booking['seat']}."
        )
        cancelled = bool(booking.get("cancelled"))
        if cancelled:
            summary += " This booking has already been cancelled by the passenger."
        return [
            SlotSet("booking_found", True),
            SlotSet("booking_summary", summary),
            SlotSet("booking_is_cancelled", cancelled),
        ]


class ActionCancelBooking(Action):
    def name(self) -> Text:
        return "action_cancel_booking"

    async def run(
        self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict
    ) -> List[Dict[Text, Any]]:
        booking = _find_booking(tracker)
        if booking is None:
            return [SlotSet("booking_found", False), SlotSet("booking_cancelled", False)]

        if booking.get("cancelled"):
            return [
                SlotSet("booking_cancelled", True),
                SlotSet("refund_summary", "It was already cancelled earlier, so no further refund applies."),
            ]
        _record_change(tracker, cancelled=True)
        return [SlotSet("booking_cancelled", True), SlotSet("refund_summary", _refund_summary(booking))]


class ActionChangeSeat(Action):
    def name(self) -> Text:
        return "action_change_seat"

    async def run(
        self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict
    ) -> List[Dict[Text, Any]]:
        booking = _find_booking(tracker)
        # The change_seat flow stops before this for cancelled bookings; this guard keeps the
        # action from ever moving a seat on one.
        if booking is None or booking.get("cancelled") or booking["fare"] == "Basic":
            return [SlotSet("seat_changed", False)]

        seat = SEATS_BY_PREFERENCE.get(tracker.get_slot("seat_preference") or "", "17C")
        _record_change(tracker, seat=seat)
        return [SlotSet("seat_changed", True), SlotSet("new_seat", seat)]
