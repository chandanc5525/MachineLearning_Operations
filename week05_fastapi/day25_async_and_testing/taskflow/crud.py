from sqlalchemy.orm import Session

from exceptions import NotTaskOwnerError, TaskNotFoundError
from models import TaskModel, UserModel
from schemas import TaskCreate, TaskUpdate, UserCreate
from security import hash_password


# --- users -------------------------------------------------------------------
def get_user_by_username(db: Session, username: str) -> UserModel | None:
    return db.query(UserModel).filter(UserModel.username == username).first()


def create_user(db: Session, data: UserCreate) -> UserModel:
    user = UserModel(username=data.username, email=data.email, hashed_password=hash_password(data.password))
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


# --- tasks (always scoped to the owner) ----------------------------------------
def create_task(db: Session, data: TaskCreate, owner_id: int) -> TaskModel:
    task = TaskModel(**data.model_dump(), owner_id=owner_id)
    db.add(task)
    db.commit()
    db.refresh(task)
    return task


def get_task(db: Session, task_id: int, owner_id: int) -> TaskModel:
    task = db.get(TaskModel, task_id)
    if task is None:
        raise TaskNotFoundError(task_id)
    if task.owner_id != owner_id:
        raise NotTaskOwnerError()
    return task


def list_tasks(db: Session, owner_id: int, done: bool | None, skip: int, limit: int) -> list[TaskModel]:
    q = db.query(TaskModel).filter(TaskModel.owner_id == owner_id)
    if done is not None:
        q = q.filter(TaskModel.done == done)
    return q.order_by(TaskModel.id).offset(skip).limit(limit).all()


def update_task(db: Session, task_id: int, owner_id: int, data: TaskUpdate) -> TaskModel:
    task = get_task(db, task_id, owner_id)
    for field, value in data.model_dump(exclude_unset=True).items():
        setattr(task, field, value)
    db.commit()
    db.refresh(task)
    return task


def delete_task(db: Session, task_id: int, owner_id: int) -> None:
    db.delete(get_task(db, task_id, owner_id))
    db.commit()
