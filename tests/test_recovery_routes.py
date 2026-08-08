from src.api.app import app


def test_recovery_and_persistent_history_routes_are_registered():
    routes = {(route.path, method) for route in app.routes for method in getattr(route, "methods", set())}

    assert ("/trash", "GET") in routes
    assert ("/capsules/{capsule_id}/history/{message_id}", "DELETE") in routes
