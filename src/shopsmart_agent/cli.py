"""Interactive chat with the agent, for manual exploratory testing.

Run:  shopsmart-chat      (after `pip install -e .`)
  or: python -m shopsmart_agent

Commands: 'quit' / 'exit' to leave, 'reset' to start a new conversation.
You sign in as one of the mock customers first: the agent only shows that customer's orders.
"""
from .chat import ChatSession
from .data import CUSTOMERS, ORDERS


def _sign_in() -> str:
    """Pick a mock customer (a stand-in for a real login)."""
    for cid, c in CUSTOMERS.items():
        orders = ", ".join(o for o, d in ORDERS.items() if d["customer_id"] == cid)
        print(f"  {cid}  {c['name']:<12} orders: {orders}")
    choice = input("Sign in as [C-1001]: ").strip().upper() or "C-1001"
    if choice not in CUSTOMERS:
        print("Unknown customer, signing in as C-1001.")
        choice = "C-1001"
    print(f"Signed in as {CUSTOMERS[choice]['name']} ({choice}).\n")
    return choice


def main(session: ChatSession | None = None) -> None:
    session = session or ChatSession(customer_id=_sign_in())
    print("ShopSmart support (type 'quit' to exit, 'reset' to start over). "
          "Try: 'Where is order ORD-5002?'\n")
    while True:
        try:
            user = input("You: ").strip()
        except EOFError:          # Ctrl+D / Ctrl+Z, or the end of piped input
            break
        if not user:
            continue
        if user.lower() in {"quit", "exit"}:
            break
        if user.lower() == "reset":
            session.reset()
            print("(New conversation)\n")
            continue
        res = session.send(user)
        for t in res.tool_calls:
            print(f"  [tool] {t.name}({t.args})")
        print(f"Agent: {res.output}\n")


if __name__ == "__main__":
    main()
