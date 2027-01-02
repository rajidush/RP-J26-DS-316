"""Local dashboard profiles with a schema independent of monitoring records.

A profile can be linked to one device's monitoring records: the child_id under which
Component 3 stores that device's sessions. The link lives in its own table here, never
in the research database.

Each link is also kept as a period (when it began and ended), because a device can move
from one child's profile to another's. A session belongs to the profile the device was
linked to when the session was recorded (owned_sessions()), so a profile never shows the
sessions of a child the device was linked to before (Component 4's reviews of #101).
Every opening matches the periods to the links, because an older dashboard changes links
without writing periods.
"""

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint, DateTime, ForeignKey, Integer, String, URL, create_engine, delete, make_url, select, update,
)
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.schema import CreateTable

from db.base import as_utc, get_database_url, utcnow


AGE_GROUPS = ("Under 8", "8–10", "11–13", "14–17")
AVATARS = {"bear": "🐻 Bear", "fox": "🦊 Fox", "owl": "🦉 Owl", "rabbit": "🐰 Rabbit"}
MAX_NAME_LENGTH = 60
MAX_MONITORING_ID_LENGTH = 64  # Component 3's child_id column
PROFILE_DB_ENV = "CHILD_PROFILES_DB_PATH"
DEFAULT_PATH = Path.home() / ".parent-dashboard" / "child_profiles.db"


class ProfileError(ValueError):
    """An invalid profile operation that can be explained to a parent."""


class ProfileStorageError(RuntimeError):
    """The local profile database could not be opened."""


class Base(DeclarativeBase):
    pass


def _choices(column, options):
    values = ", ".join(f"'{option}'" for option in options)
    return CheckConstraint(f"{column} IS NULL OR {column} IN ({values})")


class _ProfileRow(Base):
    __tablename__ = "child_profiles"
    __table_args__ = (
        CheckConstraint("length(id) = 36"),
        CheckConstraint("length(submission_token) = 36"),
        CheckConstraint(f"length(trim(display_name)) BETWEEN 1 AND {MAX_NAME_LENGTH}"),
        _choices("age_group", AGE_GROUPS),
        _choices("avatar", AVATARS),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    submission_token: Mapped[str] = mapped_column(String(36), unique=True)
    display_name: Mapped[str] = mapped_column(String(MAX_NAME_LENGTH))
    age_group: Mapped[str | None] = mapped_column(String(16))
    avatar: Mapped[str | None] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(DateTime)
    updated_at: Mapped[datetime] = mapped_column(DateTime)
    archived_at: Mapped[datetime | None] = mapped_column(DateTime)


class _MonitoringLinkRow(Base):
    __tablename__ = "profile_monitoring_links"

    profile_id: Mapped[str] = mapped_column(String(36), ForeignKey("child_profiles.id"), primary_key=True)
    child_id: Mapped[str] = mapped_column(String(MAX_MONITORING_ID_LENGTH), unique=True)
    linked_at: Mapped[datetime] = mapped_column(DateTime)


class _LinkPeriodRow(Base):
    """Every link a profile has had, current (ended_at NULL) or ended, written with each link change."""
    __tablename__ = "profile_monitoring_periods"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    profile_id: Mapped[str] = mapped_column(String(36), ForeignKey("child_profiles.id"))
    child_id: Mapped[str] = mapped_column(String(MAX_MONITORING_ID_LENGTH))
    linked_at: Mapped[datetime] = mapped_column(DateTime)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime)


@dataclass(frozen=True)
class LinkPeriod:
    """A time a device was linked to one profile; ended_at is None while it still is."""
    profile_id: str
    linked_at: datetime
    ended_at: datetime | None


def session_owner(periods, moment):
    """The profile a device's session recorded at `moment` belongs to, or None. `periods` are the device's, oldest
    first (ChildProfileRepository.monitoring_periods()); a device links to one profile at a time. It is the profile
    the device was linked to at that moment. A session recorded while the device was linked to no profile:
    - before its first link, the first profile linked: the sessions that made a parent link a new device (it is
      offered only once it has one) are that child's;
    - between two links, the profile only if both are its own (unlinked and linked again, or archived, restored and
      linked again). Between two children's links it is neither's, so it is never shown to another child's parent
      (Component 4's second review of #101); after the last link ended, no one's yet."""
    before = None
    for period in periods:
        if moment < period.linked_at:
            return period.profile_id if before is None or before.profile_id == period.profile_id else None
        if period.ended_at is None or moment < period.ended_at:
            return period.profile_id
        before = period
    return None


def owned_sessions(records, profile_id, periods):
    """The records of one device (db.comp3.get_sessions_for_child()) that belong to the profile, in their order.
    Without a profile, none: a session no profile owns is never shown."""
    if profile_id is None:
        return []
    return [record for record in records
            if session_owner(periods, as_utc(datetime.fromisoformat(record["timestamp"]))) == profile_id]


@dataclass(frozen=True)
class ChildProfile:
    id: str
    display_name: str
    age_group: str | None
    avatar: str | None
    created_at: datetime
    updated_at: datetime
    archived_at: datetime | None

    @property
    def archived(self):
        return self.archived_at is not None


def _snapshot(row):
    return ChildProfile(
        row.id, row.display_name, row.age_group, row.avatar,
        as_utc(row.created_at), as_utc(row.updated_at), as_utc(row.archived_at),
    )


def _uuid(value, message):
    try:
        return str(UUID(str(value)))
    except ValueError:
        raise ProfileError(message) from None


def _details(display_name, age_group, avatar):
    name = display_name.strip() if isinstance(display_name, str) else ""
    if not name:
        raise ProfileError("Enter a display name.")
    if len(name) > MAX_NAME_LENGTH:
        raise ProfileError(f"Use {MAX_NAME_LENGTH} characters or fewer for the display name.")
    if not all(character.isprintable() or character in "\u200c\u200d" for character in name):
        raise ProfileError("Use a display name without line breaks or control characters.")
    if age_group is not None and age_group not in AGE_GROUPS:
        raise ProfileError("Choose an age group from the list.")
    if avatar is not None and (not isinstance(avatar, str) or avatar not in AVATARS):
        raise ProfileError("Choose a preset avatar from the list.")
    return dict(display_name=name, age_group=age_group, avatar=avatar)


def _monitoring_id(value):
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_MONITORING_ID_LENGTH:
        raise ProfileError("Choose monitoring records from the list.")
    return value


class ChildProfileRepository:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get(PROFILE_DB_ENV) or DEFAULT_PATH).expanduser().resolve()
        research_db = make_url(get_database_url())
        if (
            research_db.get_backend_name() == "sqlite"
            and research_db.database
            and self.path == Path(research_db.database).resolve()
        ):
            raise ProfileStorageError("Profile storage requires a separate database.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._engine = create_engine(
            URL.create("sqlite", database=str(self.path)), hide_parameters=True,
        )
        self._session = sessionmaker(self._engine)
        try:
            with self._engine.begin() as connection:
                connection.execute(CreateTable(_ProfileRow.__table__, if_not_exists=True))
                connection.execute(CreateTable(_MonitoringLinkRow.__table__, if_not_exists=True))
                connection.execute(CreateTable(_LinkPeriodRow.__table__, if_not_exists=True))
            self._reconcile_periods()
        except SQLAlchemyError:
            self.close()
            raise

    def close(self):
        self._engine.dispose()

    def _reconcile_periods(self):
        """Match the periods to the links, at every opening. This code writes a link's period with every link change,
        but a dashboard from before the periods (#97) changes links without them, on the same database (Component 4's
        second review of #101). It writes only if they differ:
        - a link with no current period gets one from its link time. So a link from before the periods keeps the
          sessions recorded before it, as on that dashboard; an earlier handover of the device was not recorded;
        - a current period whose link is gone ends at the earliest time the records show it had: when its profile
          was archived, or when the profile or the device was linked again; failing those, now."""
        with self._session.begin() as session:
            links = session.scalars(select(_MonitoringLinkRow)).all()
            current = session.scalars(select(_LinkPeriodRow).where(_LinkPeriodRow.ended_at.is_(None))).all()
            linked = {(link.profile_id, link.child_id) for link in links}
            for period in current:
                if (period.profile_id, period.child_id) not in linked:
                    period.ended_at = self._end_of_unrecorded_link(session, period, links)
            with_period = {(period.profile_id, period.child_id) for period in current if period.ended_at is None}
            for link in links:
                if (link.profile_id, link.child_id) not in with_period:
                    session.add(_LinkPeriodRow(profile_id=link.profile_id, child_id=link.child_id,
                                               linked_at=link.linked_at))

    @staticmethod
    def _end_of_unrecorded_link(session, period, links):
        ends = [utcnow(), session.get(_ProfileRow, period.profile_id).archived_at]
        ends += [link.linked_at for link in links
                 if link.profile_id == period.profile_id or link.child_id == period.child_id]
        return max(as_utc(period.linked_at), min(as_utc(end) for end in ends if end is not None))

    @staticmethod
    def _end_period(session, profile_id, now):
        session.execute(update(_LinkPeriodRow)
                        .where(_LinkPeriodRow.profile_id == profile_id, _LinkPeriodRow.ended_at.is_(None))
                        .values(ended_at=now))

    def create(self, display_name, *, submission_token, age_group=None, avatar=None):
        token = _uuid(submission_token, "Reopen the add profile form and try again.")
        details = _details(display_name, age_group, avatar)
        now = utcnow()
        with self._session.begin() as session:
            statement = insert(_ProfileRow).values(
                id=str(uuid4()), submission_token=token, created_at=now, updated_at=now, **details,
            )
            session.execute(statement.on_conflict_do_nothing(index_elements=["submission_token"]))
            row = session.scalar(select(_ProfileRow).where(_ProfileRow.submission_token == token))
            return _snapshot(row)

    def get(self, profile_id):
        with self._session() as session:
            return _snapshot(self._get(session, profile_id))

    def list_profiles(self, *, archived=False):
        return self._list(archived=archived)

    def _list(self, *, archived=None):
        statement = select(_ProfileRow).order_by(_ProfileRow.created_at, _ProfileRow.id)
        if archived is not None:
            column = _ProfileRow.archived_at
            statement = statement.where(column.is_not(None) if archived else column.is_(None))
        with self._session() as session:
            return [_snapshot(row) for row in session.scalars(statement)]

    def link_monitoring(self, profile_id, child_id):
        """Link a profile to the device whose sessions Component 3 stores under child_id."""
        child_id = _monitoring_id(child_id)
        with self._session.begin() as session:
            profile = self._get(session, profile_id)
            if profile.archived_at is not None:
                raise ProfileError("Restore this profile before editing it.")
            owner = session.scalar(
                select(_MonitoringLinkRow.profile_id).where(_MonitoringLinkRow.child_id == child_id)
            )
            if owner not in (None, profile.id):
                raise ProfileError("These monitoring records are already linked to another profile.")
            if owner == profile.id:
                return      # already linked to this device: its period goes on
            now = utcnow()
            self._end_period(session, profile.id, now)     # its link to another device, if any
            session.add(_LinkPeriodRow(profile_id=profile.id, child_id=child_id, linked_at=now))
            session.merge(_MonitoringLinkRow(profile_id=profile.id, child_id=child_id, linked_at=now))

    def unlink_monitoring(self, profile_id):
        """Remove the profile's link; the profile and every stored session stay."""
        with self._session.begin() as session:
            profile = self._get(session, profile_id)
            session.execute(delete(_MonitoringLinkRow).where(_MonitoringLinkRow.profile_id == profile.id))
            self._end_period(session, profile.id, utcnow())

    def monitoring_links(self):
        """Every profile's linked monitoring child_id. An archived profile has none: archiving releases it."""
        statement = select(_MonitoringLinkRow.profile_id, _MonitoringLinkRow.child_id)
        with self._session() as session:
            return dict(session.execute(statement).all())

    def monitoring_periods(self):
        """Every device's link periods, oldest first: {child_id: (LinkPeriod, ...)}, for owned_sessions()."""
        statement = select(_LinkPeriodRow).order_by(_LinkPeriodRow.linked_at, _LinkPeriodRow.id)
        periods = {}
        with self._session() as session:
            for row in session.scalars(statement):
                periods.setdefault(row.child_id, []).append(
                    LinkPeriod(row.profile_id, as_utc(row.linked_at), as_utc(row.ended_at)))
        return {child_id: tuple(device) for child_id, device in periods.items()}

    def list_all(self):
        """Read active and archived profiles together for a consistent page snapshot."""
        return self._list()

    def edit(self, profile_id, display_name, *, age_group=None, avatar=None):
        return self._change(
            profile_id, archived=False, error="Restore this profile before editing it.",
            **_details(display_name, age_group, avatar),
        )

    def archive(self, profile_id):
        """Archive an active profile and release its monitoring link in the same transaction, so another
        profile can link that device (Component 4's review of #97). Restoring does not bring the link back;
        every stored session stays."""
        return self._change(profile_id, archived=False, release_link=True, archived_at=utcnow())

    def restore(self, profile_id):
        return self._change(profile_id, archived=True, archived_at=None)

    @staticmethod
    def _get(session, profile_id):
        key = _uuid(profile_id, "This profile could not be found.")
        row = session.get(_ProfileRow, key)
        if row is None:
            raise ProfileError("This profile could not be found.")
        return row

    def _change(self, profile_id, *, archived, error=None, release_link=False, **values):
        key = _uuid(profile_id, "This profile could not be found.")
        column = _ProfileRow.archived_at
        status = column.is_not(None) if archived else column.is_(None)
        with self._session.begin() as session:
            result = session.execute(
                update(_ProfileRow).where(_ProfileRow.id == key, status)
                .values(updated_at=utcnow(), **values)
            )
            row = self._get(session, key)
            if not result.rowcount and error:
                raise ProfileError(error)
            if release_link and result.rowcount:
                session.execute(delete(_MonitoringLinkRow).where(_MonitoringLinkRow.profile_id == key))
                self._end_period(session, key, values["archived_at"])
            return _snapshot(row)
