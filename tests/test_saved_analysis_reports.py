"""Analysis-page reports must get a Report row so Saved Reports lists them."""

from flask import Flask

from webapp.extensions import db
from webapp.models import Analysis, Dataset, Report, User
from webapp.routes import phase4_routes


def test_record_report_creates_linked_rows(monkeypatch):
    app = Flask(__name__)
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite://"
    db.init_app(app)

    with app.test_request_context():
        db.create_all()
        user = User(name="t", email="t@example.com")
        user.set_password("x")
        db.session.add(user)
        db.session.commit()
        monkeypatch.setattr(phase4_routes, "current_user", user)
        monkeypatch.setattr(phase4_routes, "request",
                            type("R", (), {"endpoint": "phase4.leakage_run"}))
        ds = Dataset(user_id=user.id, original_name="loans.csv",
                     stored_name="loans_x.csv", upload_path="loans_x.csv")
        db.session.add(ds)
        db.session.commit()

        phase4_routes._record_report(ds, "rid1", {"target_col": "y"})

        report = Report.query.filter_by(report_id="rid1").one()
        assert report.title == "Leakage - loans.csv"
        assert report.analysis_id == Analysis.query.one().id
        assert report.analysis.config == {"target_col": "y", "dataset_id": ds.id}
